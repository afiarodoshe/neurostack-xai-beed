# NeuroStack-XAI: Reproducible Experimental Pipeline for Multi-Class Epileptic Seizure Classification

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189FDD)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-Shapley%20Values-2a78d6)](https://shap.readthedocs.io/)
[![Venue](https://img.shields.io/badge/IEEE%20WIECON--ECE-2026-00629B)](https://github.com/afiarodoshe/neurostack-xai-beed)

This repository provides the complete codebase, configuration, and pre-computed evaluation outputs to reproduce all experiments, statistical tests, publication figures, and LaTeX tables for **NeuroStack-XAI** on the **Bangalore EEG Epilepsy Dataset (`BEED_Data.csv`)**.

> **Academic Use & Citation Requirement:** This repository accompanies our peer-reviewed paper presented at the **2026 IEEE International Women in Engineering (WIE) Conference on Electrical and Computer Engineering (WIECON-ECE)** *(IEEE Xplore indexing forthcoming)*. If you use this code, pipeline, or experimental benchmark in your research, **you must cite our paper** (see [License & Citation](#license--citation) below).

---

## Table of Contents
1. [Repository Structure](#repository-structure)
2. [Step-by-Step Reproduction Guide](#step-by-step-reproduction-guide)
3. [Model Architecture & Hyperparameters](#model-architecture--hyperparameters)
4. [Experimental Pipeline & Output Mapping](#experimental-pipeline--output-mapping)
5. [Reproducibility & Troubleshooting Notes](#reproducibility--troubleshooting-notes)
6. [License & Citation](#license--citation)

---

## Repository Structure

```text
neurostack-xai-beed/
├── notebooks/
│   └── NeuroStack_XAI_revision.ipynb   # Main experimental notebook (with saved outputs)
├── results/
│   ├── environment.json                # Exact Python, package, and CPU/RAM metadata
│   ├── reviewer1_results.json          # Data structure, calibration, robustness & literature metrics
│   ├── reviewer2_results.json          # Nested/blocked CV & full-ensemble Shapley metrics
│   ├── reviewer2_results_deletion.json # Top-k vs. random channel deletion fidelity metrics
│   ├── figures/                        # Publication figures (.pdf and 300-DPI .png)
│   └── latex/                          # Formatted LaTeX table rows (.tex)
├── CITATION.cff                        # GitHub citation metadata file
├── requirements.txt                    # Required Python libraries
└── README.md
```

---

## Step-by-Step Reproduction Guide

### Step 1: Clone the Repository and Install Dependencies
Clone this repository and install the required packages in a Python 3.10+ environment:

```bash
git clone [https://github.com/afiarodoshe/neurostack-xai-beed.git](https://github.com/afiarodoshe/neurostack-xai-beed.git)
cd neurostack-xai-beed

# Optional: create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install jupyter
```

> **Running in Google Colab?** Open `notebooks/NeuroStack_XAI_revision.ipynb` directly in Colab—Cell 1 automatically installs `xgboost` and `shap` if they are not already present.

---

### Step 2: Place the Dataset (`BEED_Data.csv`)
Download the **Bangalore EEG Epilepsy Dataset (`BEED_Data.csv`)** from the UCI Machine Learning Repository (`DOI: 10.24432/C5K33B`) and place it in either:
- The repository root: `./BEED_Data.csv`, **or**
- A data subfolder: `./data/BEED_Data.csv`

*(If running in Google Colab without the file in the working directory, Cell 3 automatically opens an interactive upload prompt.)*

Cell 3 validates the dataset schema before running any experiments:
- **Shape:** `8,000` instances $\times$ `17` columns (`16` continuous EEG channels `X1`–`X16` + target label `y`)
- **Balanced Classes:** `2,000` samples per class (`0`: Healthy, `1`: Generalized, `2`: Focal, `3`: Seizure-event)

---

### Step 3: Configure Runtime Mode & Random Seed
In **Code Cell 2**, verify the global configuration flags before execution:

```python
FAST = False  # False = full paper reproduction (~35–45 min); True = quick verification (~10 min)
SEED = 42     # Fixed global random seed for splits, learners, Shapley sampling, and perturbations
```

| Mode | Outer CV Repeats | Shapley Explained Rows | Robustness Monte Carlo Draws | Approx. Runtime |
| :--- | :---: | :---: | :---: | :---: |
| `FAST = False` *(Paper)* | $3 \times 5 = 15$ folds | All `1,600` test rows | `10` draws / level | ~35–45 min |
| `FAST = True` *(Check)* | $1 \times 5 = 5$ folds | `200` test rows | `3` draws / level | ~10 min |

---

### Step 4: Execute the Notebook
Launch Jupyter and run all cells sequentially from top to bottom:

```bash
jupyter notebook notebooks/NeuroStack_XAI_revision.ipynb
```

Select **Kernel → Restart & Run All**. All output directories (`results/`, `results/figures/`, `results/latex/`) are generated automatically.

---

### Step 5: Verify Generated Artifacts
After execution completes, confirm the following outputs inside `results/`:
1. **`results/environment.json`** — Logs your Python, NumPy, SciPy, scikit-learn, XGBoost, SHAP, and hardware specifications.
2. **`results/reviewer1_results.json`**, **`results/reviewer2_results.json`**, and **`results/reviewer2_results_deletion.json`** — Machine-readable summaries corresponding to every table and statistical test.
3. **`results/figures/*.pdf` & `*.png`** — Vector and 300-DPI figures.
4. **`results/latex/*.tex`** — Formatted LaTeX table rows ready for manuscript compilation.
5. **`beed_revision_results.zip`** — Compressed archive of the entire `results/` directory.

---

## Model Architecture & Hyperparameters

**NeuroStack-XAI** is a two-stage heterogeneous stacking ensemble (`SEED = 42` across all stochastic components):

| Stage | Model | Key Hyperparameters | Input $\rightarrow$ Output |
| :--- | :--- | :--- | :--- |
| **Level-0 Base 1** | **Extra Trees** | `n_estimators=100`, `max_features="sqrt"`, `criterion="gini"` | $\mathbb{R}^{16} \rightarrow \Delta^3$ |
| **Level-0 Base 2** | **XGBoost** | `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `eval_metric="mlogloss"` | $\mathbb{R}^{16} \rightarrow \Delta^3$ |
| **Level-0 Base 3** | **Random Forest** | `n_estimators=100`, `max_features="sqrt"`, `criterion="gini"` | $\mathbb{R}^{16} \rightarrow \Delta^3$ |
| **Level-0 Base 4** | **MLP** | `hidden_layer_sizes=(128, 64)`, `activation="relu"`, `early_stopping=True`, `max_iter=500` | $\mathbb{R}^{16} \rightarrow \Delta^3$ |
| **Level-1 Meta** | **Logistic Regression** | Multinomial, `C=1.0`, `solver="lbfgs"`, `max_iter=2000` (trained on 5-fold OOF probabilities) | $\mathbb{R}^{16} \rightarrow \Delta^3$ |

---

## Experimental Pipeline & Output Mapping

Each numbered section in `notebooks/NeuroStack_XAI_revision.ipynb` maps directly to a validation module and its exported files:

| Section | Experiment Description | Generated Output Files |
| :--- | :--- | :--- |
| **1. Data Structure** | Within-row inter-channel Pearson correlations, modulo-4 periodic structure, and file-order row-to-row autocorrelation (lags 1–25). | `results/figures/fig_channel_correlation_by_class.{pdf,png}`<br>`results/figures/fig_row_autocorrelation.{pdf,png}` |
| **2. Held-Out Split** | Stratified 80/20 train–test benchmark across 7 metrics (Acc, Prec, Rec, F1, OvR AUC, MCC, $\kappa$) vs. 6 baselines + exact McNemar test. | `results/latex/table_heldout_reproduced.tex` |
| **3. Nested & Blocked CV** | Leak-free nested repeated stratified 5-fold CV ($3 \times 5$) and contiguous file-order blocked 5-fold CV + Wilcoxon signed-rank tests. | `results/latex/table_nested_cv.tex` |
| **4. Full-Ensemble XAI** | Interventional permutation Shapley values (`10` antithetic permutations, `50` background samples) vs. Extra Trees TreeSHAP + top-$k$ channel deletion test ($k \in \{1, 2, 4\}$). | `results/figures/fig_shap_full_ensemble_vs_extratrees.{pdf,png}`<br>`results/latex/table_shap_two_columns.tex` |
| **5. Calibration** | 15-bin Expected Calibration Error (ECE), multiclass Brier score, log-loss, simplex check, and reliability diagrams. | `results/figures/fig_reliability_diagrams.{pdf,png}`<br>`results/latex/table_calibration.tex` |
| **6. Artifact Robustness** | Monte Carlo stress-tests under AWGN ($\text{SNR} \in [\infty, 0]\text{ dB}$), gain mismatch ($g \le 0.5$), DC drift ($s \le 1.0$), spikes ($p \le 0.10$), and channel dropout ($k \le 6$). | Stored in `results/reviewer1_results.json` (`artifact_robustness`) |
| **7. Literature Comparison** | Reimplementation of Subspace 1-NN ($30$ learners, $8/16$ features) and Fine Gaussian SVM ($\gamma = 1.0$) across random 70/15/15, contiguous 70/15/15, and blocked 5-fold CV. | `results/latex/table_comparison_reimplemented.tex`<br>`results/latex/table_comparison_literature.tex` |
| **8. Channel Grouping** | Maps top-5 global and top-3 per-class Shapley features to empirical `(j - 1) mod 4` correlation groups. | Stored in `results/reviewer1_results.json` (`channel_groups`) |
| **9. Export & Packaging** | Exports all JSON summaries, optionally runs `fill_numbers.py` if `FILL_PAPER = True`, and bundles `results/`. | `results/reviewer1_results.json`, `results/reviewer2_results.json`, `results/reviewer2_results_deletion.json`, `beed_revision_results.zip` |

---

## Reproducibility & Troubleshooting Notes

- **Required Libraries (`xgboost` & `shap`):** If `xgboost` is missing, the code falls back to `HistGradientBoostingClassifier` and prints a warning. Verify that both `"xgboost"` and `"shap"` show installed version strings (not `"NOT INSTALLED"`) in `results/environment.json`.
- **Strict Leakage Prevention:** In both the held-out evaluation (Section 2) and every outer fold of Nested CV (Section 3), the 5-fold out-of-fold probability matrix used to train the Level-1 Logistic Regression meta-learner is computed exclusively within the training partition.
- **Optional LaTeX Manuscript Macro Population:** In Section 9, `FILL_PAPER` defaults to `False`. If you have the companion manuscript template archive (`reviewer2_regenerate.zip`), set `FILL_PAPER = True` to populate inline numerical macros into `results/main.tex`.

---

## License & Citation

This repository is provided for academic and research reproducibility. If you use this code, experimental pipeline, or benchmark results in your work, please cite both our **NeuroStack-XAI** conference paper and the UCI Bangalore EEG Epilepsy Dataset (`BEED`):

### BibTeX
```bibtex
@inproceedings{muntakim2026neurostack,
  author    = {Muntakim, Afia and Das, Saurav Chandra and Alif, Abidul Islam and Islam, Muhammad Usama and Hossain, Mohammad Mobarak},
  title     = {{NeuroStack-XAI}: An Explainable Stacking Ensemble for Four-Class {EEG} Seizure Classification Using the {BEED} Dataset},
  booktitle = {Proceedings of the 2026 IEEE International Women in Engineering (WIE) Conference on Electrical and Computer Engineering (WIECON-ECE)},
  year      = {2026},
  address   = {Dhaka, Bangladesh},
  month     = oct,
  isbn      = {979-8-3195-1444-8},
  publisher = {IEEE},
  note      = {Forthcoming in IEEE Xplore}
}
```

### IEEE Style
> A. Muntakim, S. C. Das, A. I. Alif, M. U. Islam, and M. M. Hossain, "NeuroStack-XAI: An Explainable Stacking Ensemble for Four-Class EEG Seizure Classification Using the BEED Dataset," in *Proc. 2026 IEEE Int. Women in Engineering (WIE) Conf. on Electrical and Computer Engineering (WIECON-ECE)*, Dhaka, Bangladesh, Oct. 23–24, 2026, ISBN: 979-8-3195-1444-8 *(forthcoming in IEEE Xplore)*.

### Dataset Attribution
> Najmusseher and P. K. Nizar Banu, "BEED: Bangalore EEG Epilepsy Dataset," UCI Machine Learning Repository, 2024, DOI: `10.24432/C5K33B`.
