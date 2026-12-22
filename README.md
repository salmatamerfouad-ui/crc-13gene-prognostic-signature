# crc-13gene-prognostic-signature

Python replication of a 13-gene LASSO + GBM prognostic signature for colorectal cancer (Xun et al., 2024), trained on GSE39582 and validated on GSE17536 and TCGA COAD/READ.

**Reference paper:** Xun D, Li X, Huang L, Zhao Y, Chen J, Qi X. *Machine learning-based analysis identifies a 13-gene prognostic signature to improve the clinical outcomes of colorectal cancer.* J Gastrointest Oncol. 2024;15(5):2100-2116. [doi:10.21037/jgo-24-325](https://doi.org/10.21037/jgo-24-325)
|

## Repository structure

```
crc-13gene-prognostic-signature/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── CRC_13gene_signature_replication.ipynb   # main analysis, run with outputs
├── src/
│   └── crc_13gene_signature.py                  # same code as a script 
├── data/
│   ├── README.md                                # where each dataset comes from
│   ├── raw/                                     # GEO series matrices 
│   └── processed/                               # GPL570 map and TCGA files
├── results/
│   ├── figures/                                 # 4 PNG figures
│   └── tables/                                  # 13 CSV tables
└── docs/                                        # research paper
```

## Workflow

1. Load expression data; map probes to genes (highest-mean probe per gene); z-score each gene within each cohort.
2. Univariate Cox screen of every gene in all three cohorts; overlap of genes significant (P < 0.05) in the same direction.
3. LASSO-Cox on the paper's 22 overlap genes in GSE39582, λ chosen by 10-fold CV.
4. Cox gradient boosting (GBM) on the 13 signature genes, giving the risk score.
5. Validation: C-index, Kaplan-Meier by optimal cut-off, time-dependent ROC (1, 2, 3 years).
6. Multivariable Cox (stage, sex, age, risk score), and risk score vs clinical features.



## How to run

```bash
git clone https://github.com/<salmatamerfouad-ui>/crc-13gene-prognostic-signature.git
cd crc-13gene-prognostic-signature
pip install -r requirements.txt
# download the two GEO series matrices into data/raw/ (see data/README.md)
cd notebooks
jupyter notebook CRC_13gene_signature_replication.ipynb   # then Run All (about 3 minutes)
```

Results are written to `results/figures/` and `results/tables/`.



