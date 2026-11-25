# ML project, team 26

KBTU MSc Machine Learning group project. Dataset: UCI Adult (Census Income), the target is income >50K.

Research question: how many pairwise interactions (ranked by XGBoost SHAP interaction values) does logistic regression need to get within 0.01 PR-AUC of a tuned XGBoost?

## Team

| Name | Role |
|---|---|
| Miras Shaltayev | Feature Engineer |
| Zhassulan Kainazarov | Modelling & Deployment Lead |
| Dias Lesbay | Report Lead |

## Files

- `data/raw/` - UCI Adult files
- `src/data.py` - data loading, train/test split and CV setup used by all notebooks
- `team26_Week2_FeatureEngineering.ipynb` and `.pdf` - week 2
- `requirements.txt` - package versions

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyterlab
```

Run the notebooks from the repo root, they read `data/raw/` with relative paths.

scikit-learn has to be 1.8 or newer. We use `LogisticRegression(l1_ratio=1)` for L1, and older versions ignore `l1_ratio` without `penalty="elasticnet"`.

## Split and CV

- 48,842 rows (adult.data + adult.test), 48,790 after removing duplicates
- test set: 20%, stratified, random_state=42
- CV: StratifiedKFold(5, shuffle=True, random_state=42)
- metric: PR-AUC (average_precision)

```python
from src.data import split, CV, SCORING

X_train, X_test, y_train, y_test = split()
```

Data: https://archive.ics.uci.edu/dataset/2/adult
