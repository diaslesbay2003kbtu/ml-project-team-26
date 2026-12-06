"""Streamlit app: income >50K prediction with a SHAP explanation (team 26, UCI Adult)."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.data import FORM_FEATURES
from src.pairs import feature_groups

MODELS_DIR = Path(__file__).resolve().parent / "models"
THRESHOLD = 0.5

EDUCATION = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6, "11th": 7, "12th": 8,
    "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11, "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14,
    "Prof-school": 15, "Doctorate": 16,
}
OPTIONS = {
    "workclass": ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov",
                  "Without-pay", "Never-worked", "Unknown"],
    "marital-status": ["Married-civ-spouse", "Divorced", "Never-married", "Separated", "Widowed",
                       "Married-spouse-absent", "Married-AF-spouse"],
    "occupation": ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Prof-specialty",
                   "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                   "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces", "Unknown"],
    "relationship": ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"],
    "race": ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
    "sex": ["Female", "Male"],
    "native-country": ["United-States", "Mexico", "Philippines", "Germany", "Canada", "Puerto-Rico", "El-Salvador",
                       "India", "Cuba", "England", "Jamaica", "South", "China", "Italy", "Dominican-Republic",
                       "Vietnam", "Guatemala", "Japan", "Poland", "Columbia", "Taiwan", "Haiti", "Iran", "Portugal",
                       "Nicaragua", "Peru", "Greece", "France", "Ecuador", "Ireland", "Hong", "Cambodia",
                       "Trinadad&Tobago", "Laos", "Thailand", "Yugoslavia", "Outlying-US(Guam-USVI-etc)",
                       "Honduras", "Hungary", "Scotland", "Holand-Netherlands", "Unknown"],
}
EXAMPLES = {
    "Custom person": None,
    "Example 1: high-income profile (model is right)": {
        "age": 40, "workclass": "Self-emp-not-inc", "education": "Prof-school", "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty", "relationship": "Husband", "race": "White", "sex": "Male",
        "capital-gain": 0, "capital-loss": 0, "hours-per-week": 45, "native-country": "United-States"},
    "Example 2: married clerk with high income (model misses)": {
        "age": 32, "workclass": "Private", "education": "Some-college", "marital-status": "Married-civ-spouse",
        "occupation": "Adm-clerical", "relationship": "Wife", "race": "Black", "sex": "Female",
        "capital-gain": 0, "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"},
    "Example 3: young never-married worker": {
        "age": 22, "workclass": "Private", "education": "Some-college", "marital-status": "Never-married",
        "occupation": "Sales", "relationship": "Not-in-family", "race": "White", "sex": "Male",
        "capital-gain": 0, "capital-loss": 0, "hours-per-week": 25, "native-country": "United-States"},
}
DEFAULT = EXAMPLES["Example 1: high-income profile (model is right)"]


@st.cache_resource
def load_models():
    return joblib.load(MODELS_DIR / "xgboost.joblib"), joblib.load(MODELS_DIR / "lr_shap_pairs.joblib")


def apply_example():
    example = EXAMPLES[st.session_state["example"]]
    if example:
        for key, value in example.items():
            st.session_state[f"f_{key}"] = value


def person_frame(values):
    row = {
        "age": values["age"], "workclass": values["workclass"], "education-num": EDUCATION[values["education"]],
        "marital-status": values["marital-status"], "occupation": values["occupation"],
        "relationship": values["relationship"], "race": values["race"], "sex": values["sex"],
        "capital-gain": values["capital-gain"], "capital-loss": values["capital-loss"],
        "hours-per-week": values["hours-per-week"], "native-country": values["native-country"],
    }
    frame = pd.DataFrame([row], columns=FORM_FEATURES)
    return frame.replace("Unknown", np.nan)


def shap_by_feature(xgb_pipeline, frame):
    names = [n.split("__", 1)[1] for n in xgb_pipeline[:-1].get_feature_names_out()]
    ready = pd.DataFrame(xgb_pipeline[:-1].transform(frame), columns=names)
    explanation = shap.TreeExplainer(xgb_pipeline[-1])(ready)
    groups = feature_groups(names)
    values = np.array([explanation.values[0, idx].sum() for idx in groups.values()])
    shown = frame.iloc[0].reindex(list(groups)).astype(object).where(frame.iloc[0].reindex(list(groups)).notna(),
                                                                    "Unknown")
    return shap.Explanation(values=values, base_values=explanation.base_values[0],
                            data=shown.to_numpy(), feature_names=list(groups))


def probability_bar(label, probability):
    st.metric(label, f"{probability:.1%}", "income >50K" if probability >= THRESHOLD else "income <=50K",
              delta_color="off")
    st.progress(float(probability))


st.set_page_config(page_title="Income >50K predictor", page_icon="📊", layout="wide")
st.title("Income >50K predictor with SHAP explanation")
st.caption("Team 26, KBTU MSc Machine Learning. Model trained on the UCI Adult (1994 US census) data. "
           "This is a teaching demo, not a tool for real decisions about people.")

st.selectbox("Start from an example", list(EXAMPLES), key="example", on_change=apply_example)
for key, value in DEFAULT.items():
    st.session_state.setdefault(f"f_{key}", value)

left, middle, right = st.columns(3)
values = {}
with left:
    values["age"] = st.number_input("Age", 17, 90, key="f_age")
    values["education"] = st.selectbox("Education", list(EDUCATION), key="f_education")
    values["hours-per-week"] = st.number_input("Hours per week", 1, 99, key="f_hours-per-week")
    values["capital-gain"] = st.number_input("Capital gain (USD per year)", 0, 99999, step=500, key="f_capital-gain")
    values["capital-loss"] = st.number_input("Capital loss (USD per year)", 0, 4356, step=100, key="f_capital-loss")
with middle:
    values["marital-status"] = st.selectbox("Marital status", OPTIONS["marital-status"], key="f_marital-status")
    values["relationship"] = st.selectbox("Relationship", OPTIONS["relationship"], key="f_relationship")
    values["workclass"] = st.selectbox("Work class", OPTIONS["workclass"], key="f_workclass")
    values["occupation"] = st.selectbox("Occupation", OPTIONS["occupation"], key="f_occupation")
with right:
    values["sex"] = st.selectbox("Sex", OPTIONS["sex"], key="f_sex")
    values["race"] = st.selectbox("Race", OPTIONS["race"], key="f_race")
    values["native-country"] = st.selectbox("Native country", OPTIONS["native-country"], key="f_native-country")
    st.caption("Choose Unknown if a value is not known: the model was trained with missing values and "
               "treats them as a separate category.")

xgb_pipeline, lr_pipeline = load_models()
frame = person_frame(values)
xgb_probability = float(xgb_pipeline.predict_proba(frame)[0, 1])
lr_probability = float(lr_pipeline.predict_proba(frame)[0, 1])

st.divider()
st.subheader("Prediction")
col_xgb, col_lr = st.columns(2)
with col_xgb:
    probability_bar("XGBoost (main model)", xgb_probability)
with col_lr:
    probability_bar("Logistic Regression (simple model)", lr_probability)
st.caption("Probability that the yearly income of the person is above 50K USD. The class is decided at "
           f"the threshold {THRESHOLD}. In our test set the XGBoost model finds about 68% of the people with "
           "income >50K (recall) and 79% of its >50K predictions are correct (precision).")

st.subheader("Why this prediction? SHAP explanation of the XGBoost model")
explanation = shap_by_feature(xgb_pipeline, frame)
plt.figure(figsize=(9, 5))
shap.plots.waterfall(explanation, max_display=12, show=False)
plt.title("Contribution of each feature to the log-odds of income >50K")
plt.tight_layout()
st.pyplot(plt.gcf())
plt.close("all")

st.markdown(
    "The plot starts at the average prediction of the model (bottom) and adds the effect of each feature. "
    "Red bars push the prediction towards income >50K, blue bars towards <=50K. The values are in log-odds, "
    "and the one-hot and spline columns of the Pipeline are summed back to the 12 features of the form.")
