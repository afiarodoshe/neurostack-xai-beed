# NeuroStack-XAI: An Explainable Stacking Ensemble for Four-Class EEG Seizure Classification Using the BEED Dataset

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189FDD)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-Shapley%20Values-2a78d6)](https://shap.readthedocs.io/)
[![Venue](https://img.shields.io/badge/IEEE%20WIECON--ECE-2026-00629B)](https://github.com/afiarodoshe/neurostack-xai-beed)

Official repository containing the reproducible codebase, configuration, pre-computed evaluation outputs, publication figures, and LaTeX tables for **NeuroStack-XAI** on the **Bangalore EEG Epilepsy Dataset (`BEED_Data.csv`)**.

> **Academic Use & Citation Requirement:** This code and experimental benchmark accompany our peer-reviewed paper presented at the **2026 IEEE International Women in Engineering (WIE) Conference on Electrical and Computer Engineering (WIECON-ECE)** *(IEEE Xplore indexing forthcoming)*. If you use this repository, code, or experimental results in your research, **you must cite our paper** using the citation below.

---

## Citation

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

---

## Table of Contents
1. [Repository Structure](#repository-structure)
2. [Step-by-Step Reproduction Guide](#step-by-step-reproduction-guide)
3. [Model Architecture & Hyperparameters](#model-architecture--hyperparameters)
4. [Experimental Pipeline & Output Mapping](#experimental-pipeline--output-mapping)
5. [Reproducibility & Troubleshooting Notes](#reproducibility--troubleshooting-notes)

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
SEED
