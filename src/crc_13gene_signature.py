# %% [markdown]
# # Replicating a 13-gene prognostic signature for colorectal cancer (GSE39582 + GSE17536 + TCGA COAD/READ)
#
# **Reference paper:** Xun D, Li X, Huang L, Zhao Y, Chen J, Qi X. *Machine learning-based analysis identifies a 13-gene prognostic signature to improve the clinical outcomes of colorectal cancer.* J Gastrointest Oncol 2024;15(5):2100-2116. doi:10.21037/jgo-24-325
#
# **Project scope (what this notebook covers):** only the steps the paper itself performs that fall within the project topics (prognostic biomarkers, survival analysis, expression vs overall survival), using **Biopython, Pandas, SciPy, scikit-learn and lifelines**.
#
# | Paper section | In this notebook |
# |---|---|
# | Cohorts: GSE39582 (training), GSE17536 and TCGA COAD+READ (validation) | Sections 1-2 |
# | Table 1, clinical summary of GSE39582 | Section 2 |
# | Univariate Cox screen in all three cohorts and Figure 1 (three-cohort overlap, forest plot of 22 genes) | Section 3 |
# | Figure 2B-D, LASSO-Cox selection of 13 genes | Section 4 |
# | Figure 2E, GBM importance, and the LASSO + GBM risk score | Section 5 |
# | Figure 2A (C-index), 2F-G and 3A-B (KM and time-dependent ROC) | Section 6 |
# | Figure 3C, multivariable Cox | Section 7 |
# | Figure 5A, risk score vs clinical features | Section 8 |
#
# **Not covered (outside the project scope):** the 97-combination algorithm screen, the 30 published signatures, the nomogram and calibration, CIBERSORT/ESTIMATE immune analysis, GDSC drug sensitivity, GEPIA2 and HPA.
#
# **How R tools map to Python here:** `survival::coxph` → `lifelines.CoxPHFitter` (plus a fast vectorised Newton solver for the genome-wide screen); `glmnet` LASSO-Cox → `lifelines` with an L1 penalty and 10-fold CV; `gbm(distribution="coxph")` → a small Cox gradient-boosting model built on scikit-learn regression trees; `survminer::surv_cutpoint` → maximally selected log-rank statistic (minprop 0.1); `timeROC` → inverse-probability-of-censoring weighted cumulative/dynamic AUC.

# %% [markdown]
# ## 0. Setup
# Paths follow the repository layout: GEO series matrices in `data/raw/`, the GPL570 map and TCGA files in `data/processed/`, results in `results/figures/` and `results/tables/`. Run the notebook from `notebooks/`, or set `CRC_DATA_DIR` and `CRC_RESULTS_DIR`. The probe-to-gene table for the GPL570 array is read from `ANNOT` if it exists; otherwise it is downloaded once from NCBI GEO. The TCGA files are read from `TCGA_DIR` if they exist; otherwise they are downloaded once from the NCI GDC API (about 2.7 GB, 10-15 minutes).

# %%
import os, io, gzip, json, tarfile, urllib.request, warnings
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index
import Bio
warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
print("Biopython", Bio.__version__)

DATA_DIR = os.environ.get("CRC_DATA_DIR", "../data")
ANNOT    = os.path.join(DATA_DIR, "processed", "GPL570_probe2symbol.csv")
TCGA_DIR = os.path.join(DATA_DIR, "processed", "tcga")
RES      = os.environ.get("CRC_RESULTS_DIR", "../results")
FIG, TAB = os.path.join(RES, "figures"), os.path.join(RES, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
SEED = 1
HIGH, LOW = "#C0392B", "#2471A3"   # high-risk / low-risk colours used throughout

# %% [markdown]
# ## 1. Load the GEO series matrices and the GPL570 annotation
# Both cohorts are Affymetrix HG-U133 Plus 2.0 (GPL570). The series-matrix values are already log2 (RMA for GSE39582, log2 MAS5 for GSE17536). Probes are mapped to one gene symbol (probes that hit several genes are dropped) and, when several probes measure a gene, the probe with the highest mean expression is kept.

# %%
def read_series_matrix(path):
    meta, chars = {}, []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!Sample_"):
                meta.setdefault(line.split("\t")[0][8:], [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
        expr = pd.read_csv(fh, sep="\t", index_col=0, comment="!", low_memory=False)
    expr.index = expr.index.astype(str).str.strip('"')
    gsm = meta["geo_accession"]
    clin = pd.DataFrame(index=gsm)
    for row in chars:
        for i, v in enumerate(row):
            if ": " in v:
                k, val = v.split(": ", 1); clin.loc[gsm[i], k] = val
    clin["source"] = meta.get("source_name_ch1")
    return expr.apply(pd.to_numeric, errors="coerce"), clin

e39, c39 = read_series_matrix(os.path.join(DATA_DIR, "raw", "GSE39582_series_matrix.txt"))
e17, c17 = read_series_matrix(os.path.join(DATA_DIR, "raw", "GSE17536_series_matrix.txt"))
print("GSE39582 probes x samples:", e39.shape, "| GSE17536:", e17.shape)

if os.path.exists(ANNOT):
    pmap = pd.read_csv(ANNOT)
else:  # one-off download of the GPL570 platform table from NCBI GEO
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570&targ=self&form=text&view=data"
    txt = urllib.request.urlopen(url, timeout=600).read().decode("utf-8", "replace").split("\n")
    s, e = txt.index("!platform_table_begin"), txt.index("!platform_table_end")
    gpl = pd.read_csv(io.StringIO("\n".join(txt[s + 1:e])), sep="\t", low_memory=False)
    pmap = gpl[["ID", "Gene Symbol"]].dropna().rename(columns={"ID": "probe", "Gene Symbol": "symbol"})
    pmap = pmap[~pmap.symbol.str.contains("///")]
    os.makedirs(os.path.dirname(ANNOT), exist_ok=True); pmap.to_csv(ANNOT, index=False)
print("probes with a single gene symbol:", len(pmap), "| genes:", pmap.symbol.nunique())

def to_genes(expr):
    x = expr.loc[expr.index.intersection(pmap.probe)].copy()
    x.insert(0, "symbol", pmap.set_index("probe").loc[x.index, "symbol"].values)
    x["_mean"] = x.drop(columns="symbol").mean(axis=1)
    return x.sort_values("_mean", ascending=False).drop_duplicates("symbol").drop(columns="_mean").set_index("symbol")

g39, g17 = to_genes(e39), to_genes(e17)
print("gene-level matrices:", g39.shape, g17.shape)

# %% [markdown]
# ### 1b. TCGA COAD + READ (RNA-seq, NCI GDC)
# The paper's second validation cohort. Primary-tumour RNA-seq (GDC "STAR - Counts" files) for TCGA-COAD and TCGA-READ, using the TPM column, transformed to log2(TPM + 1). Genes are named by symbol; when a symbol has several Ensembl IDs, the one with the highest mean is kept (the same rule as the probes above). One tumour file per patient. Clinical data (vital status, days to death or last follow-up, sex, age, AJCC stage) come from the GDC `/cases` endpoint.

# %%
def download_tcga(out_dir, batch=40):
    api = "https://api.gdc.cancer.gov"
    def post(ep, body, raw=False):
        req = urllib.request.Request(api + ep, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        d = urllib.request.urlopen(req, timeout=600).read(); return d if raw else json.loads(d)
    os.makedirs(out_dir, exist_ok=True)
    filt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-COAD", "TCGA-READ"]}},
        {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
        {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        {"op": "=", "content": {"field": "cases.samples.sample_type", "value": "Primary Tumor"}}]}
    hits = post("/files", {"filters": filt, "fields": "file_id,cases.submitter_id", "size": 2000, "format": "JSON"})["data"]["hits"]
    files = pd.DataFrame({"file_id": [h["file_id"] for h in hits], "case": [h["cases"][0]["submitter_id"] for h in hits]})
    cols, genes = {}, None
    for b in range(0, len(files), batch):
        tf = tarfile.open(fileobj=io.BytesIO(post("/data", {"ids": list(files.file_id[b:b + batch])}, raw=True)), mode="r:gz")
        for m in tf.getmembers():
            if not m.name.endswith(".tsv"): continue
            df = pd.read_csv(tf.extractfile(m), sep="\t", comment="#"); df = df[df.gene_id.str.startswith("ENSG")].set_index("gene_id")
            cols[m.name.split("/")[0]] = df["tpm_unstranded"].astype("float32")
            if genes is None: genes = df["gene_name"]
    X = np.log2(pd.DataFrame(cols) + 1); X.insert(0, "symbol", genes.loc[X.index].values)
    X["_m"] = X.drop(columns="symbol").mean(axis=1)
    X = X.sort_values("_m", ascending=False).drop_duplicates("symbol").drop(columns="_m").set_index("symbol")
    fmap = files.drop_duplicates("case").set_index("file_id").case
    X = X[[c for c in X.columns if c in fmap.index]]; X.columns = fmap.loc[X.columns].values
    X.astype("float32").round(4).to_csv(os.path.join(out_dir, "tcga_coadread_log2tpm.csv.gz"))
    cf = {"op": "in", "content": {"field": "project.project_id", "value": ["TCGA-COAD", "TCGA-READ"]}}
    rows = []
    for h in post("/cases", {"filters": cf, "fields": "submitter_id,project.project_id,demographic.vital_status,demographic.days_to_death,"
                  "demographic.sex_at_birth,demographic.age_at_index,diagnoses.days_to_last_follow_up,diagnoses.ajcc_pathologic_stage",
                  "size": 2000, "format": "JSON"})["data"]["hits"]:
        dm, dg = h.get("demographic") or {}, h.get("diagnoses") or [{}]
        fu = [x["days_to_last_follow_up"] for x in dg if x.get("days_to_last_follow_up") is not None]
        st = [x["ajcc_pathologic_stage"] for x in dg if x.get("ajcc_pathologic_stage")]
        rows.append(dict(case=h["submitter_id"], project=h["project"]["project_id"], vital_status=dm.get("vital_status"),
                         days_to_death=dm.get("days_to_death"), days_to_last_follow_up=max(fu) if fu else None,
                         gender=dm.get("sex_at_birth"), age=dm.get("age_at_index"), ajcc_stage=st[0] if st else None))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tcga_clinical.csv"), index=False)

TCGA_EXPR, TCGA_CLIN = os.path.join(TCGA_DIR, "tcga_coadread_log2tpm.csv.gz"), os.path.join(TCGA_DIR, "tcga_clinical.csv")
if not (os.path.exists(TCGA_EXPR) and os.path.exists(TCGA_CLIN)):
    download_tcga(TCGA_DIR)
gtc = pd.read_csv(TCGA_EXPR, index_col=0)
ctc = pd.read_csv(TCGA_CLIN, index_col="case")
print("TCGA gene x patient matrix:", gtc.shape, "| clinical records:", len(ctc), ctc.project.value_counts().to_dict())

# %% [markdown]
# ## 2. Clinical data and Table 1
# OS time is in months in all cohorts (TCGA days are divided by 30.44). For survival analysis we keep **tumour** samples with OS time > 0 (GSE39582: the 19 non-tumoural mucosa samples are removed; TCGA: patients with both RNA-seq and known vital status). Gender is coded `female = 1`. TCGA AJCC stage is collapsed to 1-4 (e.g. "Stage IIIB" → 3).

# %%
s39 = pd.DataFrame({
    "time": pd.to_numeric(c39["os.delay (months)"], errors="coerce"),
    "event": pd.to_numeric(c39["os.event"], errors="coerce"),
    "age": pd.to_numeric(c39["age.at.diagnosis (year)"], errors="coerce"),
    "female": (c39["Sex"] == "Female").astype(int),
    "stage": pd.to_numeric(c39["tnm.stage"], errors="coerce"),
    "T": c39["tnm.t"], "N": c39["tnm.n"], "M": c39["tnm.m"],
    "tumour": ~c39["source"].str.contains("non tumoral")})
s17 = pd.DataFrame({
    "time": pd.to_numeric(c17["overall survival follow-up time"], errors="coerce"),
    "event": (c17["overall_event (death from any cause)"] == "death").astype(int),
    "age": pd.to_numeric(c17["age"], errors="coerce"),
    "female": (c17["gender"] == "female").astype(int),
    "stage": pd.to_numeric(c17["ajcc_stage"], errors="coerce")})

# Table 1 (all 585 GSE39582 samples)
def counts(col, order=None):
    v = col.replace("N/A", "Unknown").fillna("Unknown").astype(str).str.replace(r"\.0$", "", regex=True)
    vc = v.value_counts(); vc = vc.reindex(order) if order else vc.sort_index()
    return pd.DataFrame({"n": vc, "%": (100 * vc / len(v)).round(1)})
tab1 = pd.concat({"Gender": counts(c39["Sex"], ["Female", "Male"]),
                  "Stage": counts(c39["tnm.stage"], ["0", "1", "2", "3", "4", "Unknown"]),
                  "T stage": counts(c39["tnm.t"]), "N stage": counts(c39["tnm.n"]), "M stage": counts(c39["tnm.m"])})
display(tab1)

surv39 = s39[s39.tumour].dropna(subset=["time", "event"]); surv39 = surv39[surv39.time > 0].copy()
surv17 = s17.dropna(subset=["time", "event"]); surv17 = surv17[surv17.time > 0].copy()

roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
stc = pd.DataFrame({
    "time": np.where(ctc.vital_status == "Dead", ctc.days_to_death, ctc.days_to_last_follow_up) / 30.44,
    "event": (ctc.vital_status == "Dead").astype(int),
    "age": pd.to_numeric(ctc.age, errors="coerce"),
    "female": ctc.gender.map({"female": 1, "male": 0}),
    "stage": ctc.ajcc_stage.str.extract(r"Stage (IV|I{1,3})")[0].map(roman)}, index=ctc.index)
survtc = stc[ctc.vital_status.isin(["Alive", "Dead"])].dropna(subset=["time"])
survtc = survtc[(survtc.time > 0) & survtc.index.isin(gtc.columns)].copy()
for n, s in [("GSE39582", surv39), ("GSE17536", surv17), ("TCGA", survtc)]:
    print(f"{n}: n = {len(s)} tumours with OS, deaths = {int(s.event.sum())}, median follow-up = {s.time.median():.1f} months")

# z-score each gene within each cohort (hazard ratios are then per 1 SD of expression)
def zscore(G): return G.sub(G.mean(axis=1), axis=0).div(G.std(axis=1), axis=0)
Z39, Z17 = zscore(g39[surv39.index]), zscore(g17[surv17.index])
t39, d39 = surv39.time.values.astype(float), surv39.event.values.astype(int)
t17, d17 = surv17.time.values.astype(float), surv17.event.values.astype(int)
# TCGA: genes also measured on the GPL570 array, so the three screens test the same genes
Ztc = zscore(gtc.loc[gtc.index.intersection(g39.index), survtc.index])
ttc, dtc = survtc.time.values.astype(float), survtc.event.values.astype(int)

# %% [markdown]
# ## 3. Genome-wide univariate Cox screen (paper: Methods and Figure 1)
# A vectorised Newton-Raphson Cox fit (Breslow ties, Wald p-value) is run for every gene in each of the three cohorts; a spot check against `lifelines` follows. Expression is z-scored per cohort, so hazard ratios are per 1 SD. Genes with P < 0.05 and the same direction (HR > 1 hazardous, HR < 1 protective) in all three cohorts form the overlap (paper: Figure 1A).

# %%
def univariate_cox(Z, time, event, iters=30):
    X = Z.T.values.astype(float)
    keep = np.nanstd(X, axis=0) > 0; X = X[:, keep]
    o = np.argsort(-time, kind="mergesort"); X, t, d = X[o], time[o], event[o]
    _, first = np.unique(-t, return_index=True); last = np.r_[first[1:] - 1, len(t) - 1]
    end = last[np.searchsorted(-t[first], -t, side="right") - 1]   # risk set = all with time >= t_i
    X = X - X.mean(0); b = np.zeros(X.shape[1]); ev = d == 1
    for _ in range(iters):
        w = np.exp(np.clip(X * b, -50, 50))
        S0, S1, S2 = np.cumsum(w, 0)[end], np.cumsum(w * X, 0)[end], np.cumsum(w * X * X, 0)[end]
        grad = (X[ev] - S1[ev] / S0[ev]).sum(0)
        info = (S2[ev] / S0[ev] - (S1[ev] / S0[ev]) ** 2).sum(0)
        step = grad / info; b += step
        if np.nanmax(np.abs(step)) < 1e-9: break
    se = 1 / np.sqrt(info)
    r = pd.DataFrame({"beta": b, "se": se, "p": 2 * stats.norm.sf(np.abs(b / se))}, index=Z.index[keep])
    r["HR"] = np.exp(r.beta); r["HR_lo95"] = np.exp(r.beta - 1.96 * se); r["HR_hi95"] = np.exp(r.beta + 1.96 * se)
    return r

uni39 = univariate_cox(Z39, t39, d39); uni17 = univariate_cox(Z17, t17, d17); unitc = univariate_cox(Ztc, ttc, dtc)
uni39.to_csv(f"{TAB}/univariate_cox_GSE39582.csv"); uni17.to_csv(f"{TAB}/univariate_cox_GSE17536.csv"); unitc.to_csv(f"{TAB}/univariate_cox_TCGA.csv")

# spot check against lifelines (Efron ties, so tiny differences are expected)
for gname in ["LAMP5", "FAM83F"]:
    df = pd.DataFrame({"time": t39, "event": d39, "x": Z39.loc[gname].values})
    c = CoxPHFitter().fit(df, "time", "event")
    print(f"{gname}: lifelines HR {np.exp(c.params_['x']):.3f} (p {c.summary.p['x']:.4f}) | vectorised HR {uni39.loc[gname,'HR']:.3f} (p {uni39.loc[gname,'p']:.4f})")

sig39, sig17, sigtc = uni39[uni39.p < 0.05], uni17[uni17.p < 0.05], unitc[unitc.p < 0.05]
common = sig39.index.intersection(sig17.index)
haz = [g for g in common if sig39.loc[g, "HR"] > 1 and sig17.loc[g, "HR"] > 1]
pro = [g for g in common if sig39.loc[g, "HR"] < 1 and sig17.loc[g, "HR"] < 1]
haz3 = [g for g in haz if g in sigtc.index and sigtc.loc[g, "HR"] > 1]
pro3 = [g for g in pro if g in sigtc.index and sigtc.loc[g, "HR"] < 1]
print(f"\nPrognostic genes (P<0.05): GSE39582 = {len(sig39)}, GSE17536 = {len(sig17)}, TCGA = {len(sigtc)}")
print(f"Shared by both GEO cohorts, same direction: hazardous = {len(haz)}, protective = {len(pro)}")
print(f"Shared by all three cohorts, same direction: hazardous = {len(haz3)}, protective = {len(pro3)}")
fig1a = pd.DataFrame({"genes": ["; ".join(haz3), "; ".join(pro3)], "n": [len(haz3), len(pro3)]}, index=["hazardous (HR>1 in all 3)", "protective (HR<1 in all 3)"])
fig1a.loc["significant in GSE39582"] = ["", len(sig39)]; fig1a.loc["significant in GSE17536"] = ["", len(sig17)]; fig1a.loc["significant in TCGA"] = ["", len(sigtc)]
fig1a[["n", "genes"]].to_csv(f"{TAB}/figure1A_overlap_three_cohorts.csv")

# %%
# The paper's 22 overlap genes (Figure 1B), used as input to LASSO
genes22 = ["CALB2","PTPN14","GADD45B","KCNQ3","IGFBP3","MID2","GDI1","TSPYL2","RIMKLB","LAMP5","CLK1","FABP4","FSTL3","SEMA4C",
           "SLC18A1","ZNF552","RAB11FIP1","SLC39A8","POLD3","TBC1D14","ASRGL1","FAM83F"]
fig1 = uni39.loc[genes22, ["HR", "HR_lo95", "HR_hi95", "p"]].add_prefix("GSE39582_").join(uni17[["HR", "p"]].add_prefix("GSE17536_")).join(unitc[["HR", "p"]].add_prefix("TCGA_"))
fig1["sig_in_both_GEO"] = (fig1.GSE39582_p < 0.05) & (fig1.GSE17536_p < 0.05)
fig1["sig_in_all_3"] = fig1.sig_in_both_GEO & (fig1.TCGA_p < 0.05)
print(f"Paper's 22 genes significant in both GEO cohorts: {fig1.sig_in_both_GEO.sum()}; in all three cohorts: {fig1.sig_in_all_3.sum()}")
fig1.round(4).to_csv(f"{TAB}/figure1B_22genes_univariate.csv")
display(fig1.round(3))

# %%
# Figure 1B equivalent: forest plot of the 22 genes in GSE39582
# Shows: Forest plot of the 22 overlap genes, per-SD hazard ratio across, genes down; hazardous (HR>1) and protective (HR<1) genes.
# Methods:
# 1. GSE39582 tumours with OS > 0, expression z-scored per gene.
# 2. Univariate Cox per gene (Breslow, Wald 95% CI).
fig, ax = plt.subplots(figsize=(4.2, 5.0))
y = np.arange(len(fig1))[::-1]
col = np.where(fig1.GSE39582_HR > 1, HIGH, LOW)
ax.hlines(y, fig1.GSE39582_HR_lo95, fig1.GSE39582_HR_hi95, color=col, lw=1.2)
ax.scatter(fig1.GSE39582_HR, y, color=col, s=22, zorder=3)
ax.axvline(1, ls="--", color="0.4", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels(fig1.index, style="italic")
ax.set_xlabel("Hazard ratio per 1 SD of expression (95% CI)")
ax.set_title("GSE39582: univariate Cox of the 22 prognostic genes")
fig.savefig(f"{FIG}/fig1B_forest_22genes.png"); plt.show()

# %% [markdown]
# ## 4. LASSO-Cox selection on the 22 genes (paper: Figure 2B-D)
# Input: the paper's 22 overlap genes (so this step matches the paper exactly; Section 3 shows how many of them our three-cohort screen recovers), z-scored, GSE39582 as training cohort. `lifelines` fits an L1-penalised Cox model whose penalty is on the same per-sample scale as `glmnet`. λ is chosen by 10-fold cross-validated partial-likelihood deviance (λ.min). This cell takes about a minute.

# %%
D = pd.concat([surv39[["time", "event"]], Z39.loc[genes22].T], axis=1)
lams = np.exp(np.linspace(-7, -2.5, 19))
kf = KFold(10, shuffle=True, random_state=SEED)

def pl_deviance(lp, t, d):
    o = np.argsort(-t); lp, t, d = lp[o], t[o], d[o]
    return -2 * sum(lp[i] - np.log(np.exp(lp[t >= t[i]]).sum()) for i in np.where(d == 1)[0]) / d.sum()

rows, path = [], {}
for lam in lams:
    devs = []
    for tr, te in kf.split(D):
        c = CoxPHFitter(penalizer=lam, l1_ratio=1.0).fit(D.iloc[tr], "time", "event")
        devs.append(pl_deviance(c.predict_log_partial_hazard(D.iloc[te]).values, D.time.values[te], D.event.values[te]))
    full = CoxPHFitter(penalizer=lam, l1_ratio=1.0).fit(D, "time", "event")
    path[lam] = full.params_.where(full.params_.abs() > 1e-3, 0.0)
    rows.append((lam, np.log(lam), np.mean(devs), np.std(devs) / np.sqrt(len(devs)), int((path[lam] != 0).sum())))
cvtab = pd.DataFrame(rows, columns=["lambda", "log_lambda", "cv_deviance", "se", "n_nonzero"])
lam_min = cvtab.loc[cvtab.cv_deviance.idxmin(), "lambda"]
lasso_coef = path[lam_min][path[lam_min] != 0].sort_values()
print(f"lambda.min = {lam_min:.4f} (log = {np.log(lam_min):.2f}); genes kept = {len(lasso_coef)}")
display(cvtab.round(4))

lasso_coef.round(4).to_frame("coef").to_csv(f"{TAB}/figure2D_lasso_coefficients.csv")
display(lasso_coef.round(4).to_frame("LASSO coefficient"))

# %%
# Shows: a: LASSO coefficient paths, log lambda across, coefficient up, one line per gene; b: 10-fold CV deviance, minimum marked.
# Methods:
# 1. The 22 overlap genes, z-scored, GSE39582 tumours with OS.
# 2. L1-penalised Cox (lifelines) refitted at 19 lambda values.
# 3. 10-fold CV partial-likelihood deviance per event, mean and SE across folds.
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
P = pd.DataFrame(path).T
for g in P.columns: axs[0].plot(np.log(P.index), P[g], lw=1)
axs[0].axvline(np.log(lam_min), ls="--", color="0.4", lw=0.8)
axs[0].set_xlabel("log(lambda)"); axs[0].set_ylabel("Coefficient"); axs[0].set_title("a  LASSO coefficient paths (22 genes)", loc="left")
axs[1].errorbar(cvtab.log_lambda, cvtab.cv_deviance, yerr=cvtab.se, fmt="o", ms=3, color=HIGH, ecolor="0.6", capsize=2)
axs[1].axvline(np.log(lam_min), ls="--", color="0.4", lw=0.8)
for x, n in zip(cvtab.log_lambda[::2], cvtab.n_nonzero[::2]): axs[1].text(x, axs[1].get_ylim()[1], str(n), ha="center", va="bottom", fontsize=7)
axs[1].set_xlabel("log(lambda)"); axs[1].set_ylabel("CV partial-likelihood deviance"); axs[1].set_title("b  10-fold CV; numbers = genes kept", loc="left", pad=12)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2BC_lasso.png"); plt.show()

# %% [markdown]
# ## 5. Gradient boosting (GBM) on the 13-gene signature (paper: Figure 2E) and the risk score
# The paper's final model is "LASSO + GBM": the 13 LASSO genes feed a Cox gradient-boosting machine (R `gbm`, `distribution="coxph"`, interaction depth 3, min node 10, bag fraction 0.5, CV-selected number of trees). Below is the same algorithm built on scikit-learn regression trees: each tree is fitted to the gradient of the Cox partial likelihood and its leaves take a Newton step. As in the paper, the 13-gene signature is LAMP5, CLK1, KCNQ3, MID2, FABP4, CALB2, GDI1, ZNF552, FAM83F, SLC39A8, RAB11FIP1, TBC1D14 and SLC18A1. The number of trees is chosen by 10-fold CV deviance.
#
# The risk score is the GBM's log-hazard prediction.

# %%
def cox_grad_hess(f, t, d):
    o = np.argsort(-t, kind="mergesort"); inv = np.empty_like(o); inv[o] = np.arange(len(o))
    ts, ef, ds = t[o], np.exp(f[o]), d[o].astype(float)
    _, first = np.unique(-ts, return_index=True); last = np.r_[first[1:] - 1, len(ts) - 1]
    grp = np.searchsorted(-ts[first], -ts, side="right") - 1
    S0 = np.cumsum(ef)[last[grp]]
    A = np.cumsum((ds / S0)[::-1])[::-1][first[grp]]; B = np.cumsum((ds / S0 ** 2)[::-1])[::-1][first[grp]]
    return (ds - ef * A)[inv], (ef * A - ef ** 2 * B)[inv]

class CoxGBM:
    """Cox-likelihood gradient boosting with sklearn trees (analogue of R gbm, distribution='coxph')."""
    def __init__(self, n_trees=1500, lr=0.01, depth=3, min_leaf=10, subsample=0.5, seed=SEED):
        self.n_trees, self.lr, self.depth, self.min_leaf, self.subsample, self.seed = n_trees, lr, depth, min_leaf, subsample, seed
    def fit(self, X, t, d):
        rng = np.random.default_rng(self.seed); n, p = X.shape; f = np.zeros(n); self.trees = []; self.importance_ = np.zeros(p)
        for m in range(self.n_trees):
            idx = rng.choice(n, int(n * self.subsample), replace=False)
            g, h = cox_grad_hess(f[idx], t[idx], d[idx])
            tree = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.min_leaf, random_state=m).fit(X[idx], g)
            leaf = tree.apply(X[idx]); vals = {L: g[leaf == L].sum() / max(h[leaf == L].sum(), 1e-8) for L in np.unique(leaf)}
            self.trees.append((tree, vals)); self.importance_ += tree.tree_.compute_feature_importances(normalize=False)
            f += self.lr * np.array([vals[L] for L in tree.apply(X)])
        return self
    def predict(self, X, n_trees=None):
        f = np.zeros(len(X))
        for tree, vals in self.trees[:n_trees]: f += self.lr * np.array([vals.get(L, 0.0) for L in tree.apply(X)])
        return f

sig13 = ["LAMP5","CLK1","KCNQ3","MID2","FABP4","CALB2","GDI1","ZNF552","FAM83F","SLC39A8","RAB11FIP1","TBC1D14","SLC18A1"]   # 13-gene signature
X39, X17 = Z39.loc[sig13].T.values, Z17.loc[sig13].T.values
grid = list(range(50, 1501, 50)); cvdev = dict.fromkeys(grid, 0.0)
for tr, te in KFold(10, shuffle=True, random_state=SEED).split(X39):
    m = CoxGBM().fit(X39[tr], t39[tr], d39[tr])
    for k in grid: cvdev[k] += pl_deviance(m.predict(X39[te], k), t39[te], d39[te])
best_trees = min(cvdev, key=cvdev.get)
gbm = CoxGBM(n_trees=best_trees).fit(X39, t39, d39)
risk39 = pd.Series(gbm.predict(X39), index=surv39.index, name="risk_score")
risk17 = pd.Series(gbm.predict(X17), index=surv17.index, name="risk_score")
print(f"CV-selected number of trees: {best_trees}; risk score range in GSE39582: {risk39.min():.2f} to {risk39.max():.2f}")

imp = pd.Series(100 * gbm.importance_ / gbm.importance_.sum(), index=sig13).sort_values(ascending=False).to_frame("importance_%")
imp.round(2).to_csv(f"{TAB}/figure2E_gbm_importance.csv"); display(imp.round(2))
pd.concat([surv39, risk39], axis=1).to_csv(f"{TAB}/risk_scores_GSE39582.csv"); pd.concat([surv17, risk17], axis=1).to_csv(f"{TAB}/risk_scores_GSE17536.csv")

# %%
# Shows: GBM relative influence of the 13 signature genes, % across, genes down; CLK1 highest.
# Methods:
# 1. The 13 signature genes, z-scored, GSE39582 tumours with OS.
# 2. Cox gradient boosting (depth 3, min leaf 10, lr 0.01, bag 0.5), trees chosen by 10-fold CV.
# 3. Relative influence = summed squared-error improvement per gene, scaled to 100%.
fig, ax = plt.subplots(figsize=(3.8, 3.4))
yy = np.arange(len(imp))[::-1]
ax.barh(yy, imp["importance_%"], color="#5D6D7E")
ax.set_yticks(yy); ax.set_yticklabels(imp.index, style="italic"); ax.set_xlabel("Relative influence (%)")
ax.set_title("GBM importance of the 13 signature genes")
fig.savefig(f"{FIG}/fig2E_gbm_importance.png"); plt.show()

# %% [markdown]
# ## 6. Prognostic performance: C-index, KM by optimal cut-off, time-dependent ROC (paper: Figure 2A, 2F-G, 3A-B)
# The risk score is the LASSO + GBM log-hazard from Section 5, trained on GSE39582 only and applied unchanged to GSE17536 and TCGA (each on its own z-scores).
#
# The cut-off is the maximally selected log-rank statistic with at least 10% of patients per group (`surv_cutpoint`'s default). AUCs at 1, 2 and 3 years (12/24/36 months) use inverse-probability-of-censoring weights, as `timeROC` does.

# %%
def cindex(t, score, d): return concordance_index(t, -np.asarray(score), d)

def surv_cutpoint(score, t, d, minprop=0.1):
    s = np.asarray(score); best = (None, -np.inf)
    for c in np.unique(s):
        g = s > c
        if minprop <= g.mean() <= 1 - minprop:
            st = logrank_test(t[g], t[~g], d[g], d[~g]).test_statistic
            if st > best[1]: best = (c, st)
    return best[0]

def td_auc(t, d, score, horizon):
    km = KaplanMeierFitter().fit(t, 1 - d)   # censoring distribution
    cases, ctrls = (t <= horizon) & (d == 1), t > horizon
    w = 1 / np.clip(km.survival_function_at_times(t[cases] - 1e-8).values, 1e-8, None)
    s = np.asarray(score); sc, sn = s[cases], s[ctrls]
    return sum(w[i] * ((sn < sc[i]).sum() + 0.5 * (sn == sc[i]).sum()) for i in range(len(sc))) / (w.sum() * len(sn))

def roc_curve_ipcw(t, d, score, horizon):
    km = KaplanMeierFitter().fit(t, 1 - d); s = np.asarray(score)
    cases, ctrls = (t <= horizon) & (d == 1), t > horizon
    w = 1 / np.clip(km.survival_function_at_times(t[cases] - 1e-8).values, 1e-8, None)
    th = np.r_[np.inf, np.sort(np.unique(s))[::-1], -np.inf]
    tpr = [(w * (s[cases] > c)).sum() / w.sum() for c in th]; fpr = [(s[ctrls] > c).mean() for c in th]
    return np.array(fpr), np.array(tpr)

risktc = pd.Series(gbm.predict(Ztc.loc[sig13].T.values), index=survtc.index, name="risk_score")
pd.concat([survtc, risktc], axis=1).to_csv(f"{TAB}/risk_scores_TCGA.csv")

perf = {}
for cohort, t, d, rs in [("GSE39582", t39, d39, risk39), ("GSE17536", t17, d17, risk17), ("TCGA", ttc, dtc, risktc)]:
    cut = surv_cutpoint(rs.values, t, d); hi = rs.values > cut
    perf[cohort] = {"C-index": cindex(t, rs, d),
                    "cut-off": cut, "n high": int(hi.sum()), "n low": int((~hi).sum()),
                    "log-rank P": logrank_test(t[hi], t[~hi], d[hi], d[~hi]).p_value,
                    **{f"AUC {y}-year": td_auc(t, d, rs.values, 12 * y) for y in (1, 2, 3)}}
perf = pd.DataFrame(perf); perf.to_csv(f"{TAB}/performance_summary.csv")
display(perf.style.format(lambda v: f"{v:.3g}" if isinstance(v, float) else v))
grp39 = pd.Series(np.where(risk39 > perf.loc["cut-off", "GSE39582"], "High", "Low"), index=surv39.index)
grp17 = pd.Series(np.where(risk17 > perf.loc["cut-off", "GSE17536"], "High", "Low"), index=surv17.index)
grptc = pd.Series(np.where(risktc > perf.loc["cut-off", "TCGA"], "High", "Low"), index=survtc.index)

# %%
# Shows: a,c,e: KM overall survival, years across, survival % up, high vs low risk, per cohort; b,d,f: time-dependent ROC at 1/2/3 years with AUCs.
# Methods:
# 1. Risk score = LASSO+GBM log-hazard from the 13 signature genes, trained on GSE39582 only.
# 2. High/low groups split at each cohort's maximally selected log-rank cut-off (min 10% per group).
# 3. Kaplan-Meier curves with 95% CI and log-rank P.
# 4. IPCW cumulative/dynamic ROC at 12, 24 and 36 months.
# Changed: TCGA row (e, f) added; log-rank P moved to the lower left.
fig, axs = plt.subplots(3, 2, figsize=(7.2, 11.0))
for row, (cohort, surv, rs, grp) in enumerate([("GSE39582 (training)", surv39, risk39, grp39), ("GSE17536 (validation)", surv17, risk17, grp17),
                                               ("TCGA (validation)", survtc, risktc, grptc)]):
    ax = axs[row, 0]; fitters = []
    for lab, colr in [("High", HIGH), ("Low", LOW)]:
        m = grp == lab
        km = KaplanMeierFitter(label=f"{lab}-risk").fit(surv.time[m] / 12, surv.event[m])
        km.plot_survival_function(ax=ax, color=colr, ci_alpha=0.15, lw=1.4); fitters.append(km)
    key = cohort.split()[0]
    ax.legend(loc="upper right"); ax.text(0.03, 0.05, f"log-rank P = {perf.loc['log-rank P', key]:.1e}", transform=ax.transAxes, ha="left", fontsize=8)
    ax.set_xlabel("Time (years)"); ax.set_ylabel("Overall survival probability"); ax.set_title(f"{'ace'[row]}  {cohort}: KM by risk group", loc="left")
    # number at risk under the x-axis (written by hand; lifelines' helper breaks on recent pandas)
    ticks = np.arange(0, np.ceil(surv.time.max() / 12) + 1, 2)
    ax.set_xticks(ticks); ax.set_xlim(-0.2, ticks[-1] + 0.2)
    for j, (lab, colr) in enumerate([("High", HIGH), ("Low", LOW)]):
        tt_ = surv.time[grp == lab] / 12
        for tk in ticks:
            ax.text(tk, -0.30 - 0.08 * j, str(int((tt_ >= tk).sum())), transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=colr)
        ax.text(-0.10, -0.30 - 0.08 * j, f"{lab}", transform=ax.transAxes, ha="right", fontsize=7, color=colr)
    ax.text(-0.10, -0.22, "Number at risk", transform=ax.transAxes, ha="right", fontsize=7)
    ax = axs[row, 1]
    for y, colr in zip((1, 2, 3), ("#E67E22", "#C0392B", "#2471A3")):
        fpr, tpr = roc_curve_ipcw(surv.time.values.astype(float), surv.event.values.astype(int), rs.values, 12 * y)
        ax.plot(fpr, tpr, color=colr, lw=1.3, label=f"{y}-year AUC = {perf.loc[f'AUC {y}-year', key]:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=0.8)
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(loc="lower right"); ax.set_title(f"{'bdf'[row]}  {cohort}: time-dependent ROC", loc="left")
fig.subplots_adjust(hspace=0.8, wspace=0.35, left=0.17); fig.savefig(f"{FIG}/fig2FG_3AB_km_roc.png"); plt.show()

# %% [markdown]
# ## 7. Multivariable Cox regression (paper: Figure 3C)
# Stage (numeric 1-4), gender (female = 1), age (years) and the risk score, fitted with `lifelines` in each of the three cohorts. Tumours with missing stage, sex or age are left out, as are the 4 stage-0 tumours in GSE39582.

# %%
mv = {}
for cohort, surv, rs in [("GSE39582", surv39, risk39), ("GSE17536", surv17, risk17), ("TCGA", survtc, risktc)]:
    df = surv[["time", "event", "stage", "female", "age"]].assign(risk_score=rs).dropna()
    df = df[df.stage >= 1]
    c = CoxPHFitter().fit(df, "time", "event")
    s = c.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    s.columns = ["HR", "lower 95%", "upper 95%", "P"]; mv[cohort] = s
    print(f"{cohort}: n = {len(df)}, events = {int(df.event.sum())}"); display(s.round(4))
pd.concat(mv).round(4).to_csv(f"{TAB}/figure3C_multivariable_cox.csv")

# %% [markdown]
# ## 8. Risk score vs clinical features (paper: Figure 5A)
# Kruskal-Wallis (stage, T, N) or Mann-Whitney (M, gender, age < 60 vs ≥ 60) tests of the risk score across groups in GSE39582.

# %%
cl = surv39.assign(risk=risk39)
cl["age_group"] = np.where(cl.age >= 60, ">=60", "<60")
cl["gender"] = np.where(cl.female == 1, "Female", "Male")
clin_tests = []
for var in ["stage", "T", "N", "M", "gender", "age_group"]:
    sub = cl[[var, "risk"]].dropna(); sub = sub[~sub[var].astype(str).isin(["N/A", "nan", "0", "0.0", "MX", "Tis", "T0", "N+"])]
    groups = [g.risk.values for _, g in sub.groupby(var)]
    p = stats.kruskal(*groups).pvalue if len(groups) > 2 else stats.mannwhitneyu(*groups).pvalue
    clin_tests.append({"variable": var, "groups": ", ".join(f"{k} (n={len(g)}, median {g.risk.median():.2f})" for k, g in sub.groupby(var)), "P": p})
clin_tests = pd.DataFrame(clin_tests); clin_tests.to_csv(f"{TAB}/figure5A_risk_vs_clinical.csv", index=False)
display(clin_tests.style.format({"P": "{:.2e}"}))
