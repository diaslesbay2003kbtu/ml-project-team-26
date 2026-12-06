"""Static backup of the live demo: prediction and SHAP waterfall for prepared inputs, as one offline HTML file.

Usage (project environment): .venv/bin/python build_demo_backup.py <repo_dir>
"""
import base64
import io
import sys
import warnings
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data import FORM_FEATURES
from src.pairs import feature_groups

HERE = Path(__file__).resolve().parent
xgb_pipeline = joblib.load(REPO / "models" / "xgboost.joblib")
lr_pipeline = joblib.load(REPO / "models" / "lr_shap_pairs.joblib")

HIGH_INCOME = {"age": 40, "workclass": "Self-emp-not-inc", "education-num": 15, "marital-status": "Married-civ-spouse",
               "occupation": "Prof-specialty", "relationship": "Husband", "race": "White", "sex": "Male",
               "capital-gain": 0, "capital-loss": 0, "hours-per-week": 45, "native-country": "United-States"}
CLERK = {"age": 32, "workclass": "Private", "education-num": 10, "marital-status": "Married-civ-spouse",
         "occupation": "Adm-clerical", "relationship": "Wife", "race": "Black", "sex": "Female", "capital-gain": 0,
         "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}
YOUNG = {"age": 22, "workclass": "Private", "education-num": 10, "marital-status": "Never-married",
         "occupation": "Sales", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 0,
         "capital-loss": 0, "hours-per-week": 25, "native-country": "United-States"}
CASES = [
    ("Example 1: high-income profile (the model is right)", HIGH_INCOME),
    ("Example 1 with education changed to HS-grad", {**HIGH_INCOME, "education-num": 9}),
    ("Example 2: married clerk with high income (the model misses)", CLERK),
    ("Example 2 with capital gain set to 8,000", {**CLERK, "capital-gain": 8000}),
    ("Example 3: young never-married worker", YOUNG),
]


def waterfall_png(frame):
    names = [n.split("__", 1)[1] for n in xgb_pipeline[:-1].get_feature_names_out()]
    ready = pd.DataFrame(xgb_pipeline[:-1].transform(frame), columns=names)
    explanation = shap.TreeExplainer(xgb_pipeline[-1])(ready)
    groups = feature_groups(names)
    values = np.array([explanation.values[0, idx].sum() for idx in groups.values()])
    shown = frame.iloc[0].reindex(list(groups))
    data = shown.astype(object).where(shown.notna(), "Unknown").to_numpy()
    plt.figure(figsize=(9, 5))
    shap.plots.waterfall(shap.Explanation(values=values, base_values=explanation.base_values[0], data=data,
                                          feature_names=list(groups)), max_display=12, show=False)
    plt.tight_layout()
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", dpi=110)
    plt.close("all")
    return base64.b64encode(buffer.getvalue()).decode()


sections = []
for title, row in CASES:
    frame = pd.DataFrame([row], columns=FORM_FEATURES)
    xgb_probability = float(xgb_pipeline.predict_proba(frame)[0, 1])
    lr_probability = float(lr_pipeline.predict_proba(frame)[0, 1])
    inputs = "".join(f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in row.items())
    sections.append(
        f"<section><h2>{title}</h2><div class='row'><table>{inputs}</table><div>"
        f"<p class='big'>XGBoost: {xgb_probability:.1%} ({'income >50K' if xgb_probability >= 0.5 else 'income <=50K'})</p>"
        f"<p>Logistic regression: {lr_probability:.1%}</p>"
        f"<img src='data:image/png;base64,{waterfall_png(frame)}'></div></div></section>")

page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Team 26 demo backup</title><style>"
        "body{font-family:Helvetica,Arial,sans-serif;max-width:1100px;margin:24px auto;color:#222}"
        "h1{color:#1F3A5F}h2{color:#1F3A5F;margin-top:34px}.row{display:flex;gap:24px;align-items:flex-start}"
        "table{border-collapse:collapse;font-size:14px}td{border:1px solid #ccc;padding:4px 8px}"
        ".big{font-size:24px;font-weight:bold;color:#2A9D8F;margin:0 0 4px 0}img{max-width:640px}"
        "</style></head><body><h1>Income &gt;50K predictor: offline backup of the live demo</h1>"
        "<p>Static copy of the Streamlit app output for the prepared examples (team 26, UCI Adult, 1994 census data). "
        "Red bars push the prediction towards income &gt;50K, blue bars towards &le;50K, values in log-odds.</p>"
        + "".join(sections) + "</body></html>")
target = HERE / "backup" / "demo_backup.html"
target.parent.mkdir(exist_ok=True)
target.write_text(page)
print("written", target)
