"""Builds team26_Week4_TechnicalReport.pdf from report_template.html.

Usage: python build_report.py <repo_dir> [public_app_url]
The tables of the report are filled from the Week 3 notebook outputs and from results/*.csv.
"""
import csv
import html
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve()
APP_URL = sys.argv[2] if len(sys.argv) > 2 else "[URL to be inserted after deployment]"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

MODELS = ["LR baseline", "Random Forest", "Gradient Boosting", "XGBoost", "LR + SHAP pairs"]
METRICS = ["Accuracy", "Precision >50K", "Recall >50K", "F1 >50K", "Precision <=50K", "Recall <=50K", "F1 <=50K",
           "ROC-AUC", "PR-AUC", "MCC"]
SHORT = ["Acc.", "Prec. >50K", "Rec. >50K", "F1 >50K", "Prec. &le;50K", "Rec. &le;50K", "F1 &le;50K", "ROC-AUC",
         "PR-AUC", "MCC"]


def notebook_comparison():
    notebook = json.loads((REPO / "team26_Week3_Modelling.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and "comparison = pd.DataFrame(rows).T" in "".join(cell["source"]):
            text = "".join("".join(o["data"]["text/plain"]) for o in cell["outputs"] if "data" in o)
            break
    values = {}
    pattern = re.compile(r"^(?:(" + "|".join(re.escape(m) for m in METRICS) + r")\s+)?\s*(CV|test)\s+([0-9. ]+)$",
                         re.M)
    metric = None
    for label, split, numbers in pattern.findall(text):
        metric = label or metric
        values.setdefault((metric, split), []).extend(float(x) for x in numbers.split())
    assert all(len(v) == 5 for v in values.values()) and len(values) == 20, values
    return values


def results_table():
    values = notebook_comparison()
    rows = ["<table><caption>Table 2. All models and all metrics: 5-fold CV mean on the training data (CV) and score on "
            "the test set (Test), threshold 0.5 for label metrics. Best value of each column in bold.</caption>",
            "<tr><th class='l'>Model</th><th></th>" + "".join(f"<th>{s}</th>" for s in SHORT) + "</tr>"]
    for index, model in enumerate(MODELS):
        for split, label in (("CV", "CV"), ("test", "Test")):
            cells = []
            for metric in METRICS:
                column = [values[(metric, split)][i] for i in range(5)]
                value = column[index]
                text = f"{value:.4f}"
                cells.append(f"<td><b>{text}</b></td>" if value == max(column) else f"<td>{text}</td>")
            name = f"<td class='l' rowspan='2'>{html.escape(model)}</td>" if split == "CV" else ""
            rows.append(f"<tr>{name}<td>{label}</td>{''.join(cells)}</tr>")
    rows.append("</table>")
    return "\n".join(rows)


def tuning_table():
    data = [
        ("Logistic Regression (baseline)", "none", "default (max_iter=1000)", "0.7851", "&ndash;", "&ndash;"),
        ("Random Forest", "random, 50 of 144",
         "n_estimators=400, max_depth=12, min_samples_leaf=1, max_features=0.5, class_weight=None",
         "0.7533", "0.8090", "10.1"),
        ("Gradient Boosting (Hist)", "random, 50 of 108",
         "max_iter=500, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0",
         "0.8255", "0.8267", "9.1"),
        ("XGBoost", "random, 50 of 324",
         "n_estimators=536 (early stopping), max_depth=6, learning_rate=0.03, subsample=1.0, colsample_bytree=0.7, "
         "min_child_weight=1", "0.8255", "0.8294", "8.5"),
        ("LR + SHAP pairs", "grid, 35 of 35", "k=0, C=30", "0.7841", "0.7870", "7.2"),
    ]
    rows = ["<table><caption>Table 3. Tuning inside the Pipeline: best parameters, CV PR-AUC before and after "
            "tuning, and tuning time (before = default parameters; for LR + SHAP pairs k = 5, C = 1).</caption>",
            "<tr><th class='l'>Model</th><th>Search</th><th class='l'>Best parameters</th><th>CV before</th>"
            "<th>CV after</th><th>Time, min</th></tr>"]
    for name, search, params, before, after, minutes in data:
        rows.append(f"<tr><td class='l'>{name}</td><td>{search}</td><td class='l'>{params}</td><td>{before}</td>"
                    f"<td>{after}</td><td>{minutes}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def signed(value):
    if abs(value) < 0.00005:
        return "0.0000"
    return f"{value:+.4f}".replace("-", "&minus;")


def ablation_table(path, number, title):
    with open(path) as handle:
        records = list(csv.DictReader(handle))
    full = records[0]
    rows = [f"<table><caption>Table {number}. {title}</caption>",
            "<tr><th class='l'>Experiment</th><th>Cols</th><th>CV PR-AUC</th><th>Acc.</th><th>Prec.</th><th>Rec.</th>"
            "<th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>MCC</th><th>&Delta; CV</th><th>&Delta; test PR-AUC</th></tr>"]
    for record in records:
        d_cv = float(record["CV PR-AUC"]) - float(full["CV PR-AUC"])
        d_test = float(record["PR-AUC"]) - float(full["PR-AUC"])
        delta = ("&ndash;", "&ndash;") if record is full else (signed(d_cv), signed(d_test))
        rows.append(
            f"<tr><td class='l'>{html.escape(record['experiment'])}</td><td>{record['features']}</td>"
            f"<td>{float(record['CV PR-AUC']):.4f} &plusmn; {float(record['CV std']):.4f}</td>"
            f"<td>{float(record['accuracy']):.4f}</td><td>{float(record['precision']):.4f}</td>"
            f"<td>{float(record['recall']):.4f}</td><td>{float(record['F1']):.4f}</td>"
            f"<td>{float(record['ROC-AUC']):.4f}</td><td>{float(record['PR-AUC']):.4f}</td>"
            f"<td>{float(record['MCC']):.4f}</td><td>{delta[0]}</td><td>{delta[1]}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def errors_table():
    groups = [
        ("Relationship", [("Husband", 3926, 0.446, 0.279, 0.168, "72.6%"), ("Wife", 479, 0.503, 0.315, 0.181, "10.1%"),
                          ("Not-in-family", 2548, 0.097, 0.553, 0.005, "12.5%")]),
        ("Education", [("HS-grad", 3115, 0.161, 0.648, 0.016, "31.1%"),
                       ("Bachelors", 1625, 0.433, 0.162, 0.180, "23.8%"),
                       ("Masters and up", 817, 0.633, 0.110, 0.237, "10.9%")]),
        ("Occupation", [("Craft-repair", 1221, 0.227, 0.628, 0.035, "17.6%"),
                        ("Other-service", 1014, 0.042, 0.791, 0.000, "2.9%"),
                        ("Adm-clerical", 1128, 0.141, 0.434, 0.030, "8.3%"),
                        ("Exec-managerial", 1214, 0.499, 0.163, 0.189, "18.2%")]),
        ("Sex", [("Male", 6432, 0.304, 0.301, 0.084, "&ndash;"), ("Female", 3326, 0.115, 0.439, 0.015, "&ndash;")]),
        ("Race", [("White", 8353, 0.255, 0.318, 0.061, "&ndash;"), ("Black", 916, 0.123, 0.425, 0.019, "&ndash;")]),
        ("Capital gain", [("0", 8942, 0.204, 0.413, 0.059, "99.4%"), ("&gt; 0", 816, 0.632, 0.008, 0.010, "0.6%")]),
    ]
    rows = ["<table><caption>Table 8. Error rates of XGBoost on the test set by group (threshold 0.5). FN rate = share "
            "of the &gt;50K people of the group that are missed; FP rate = share of the &le;50K people that are "
            "called &gt;50K.</caption>",
            "<tr><th class='l'>Variable</th><th class='l'>Group</th><th>Rows</th><th>&gt;50K rate</th><th>FN rate</th>"
            "<th>FP rate</th><th>Share of all errors</th></tr>"]
    for variable, items in groups:
        for index, (group, count, rate, fn, fp, share) in enumerate(items):
            first = f"<td class='l' rowspan='{len(items)}'>{variable}</td>" if index == 0 else ""
            rows.append(f"<tr>{first}<td class='l'>{group}</td><td>{count:,}</td><td>{rate:.3f}</td><td>{fn:.3f}</td>"
                        f"<td>{fp:.3f}</td><td>{share}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def abstract_words(page):
    block = re.search(r'id="abstract">(.*?)</div>', page, re.S).group(1)
    return len(re.sub(r"<[^>]+>", " ", html.unescape(block)).split())


page = (HERE / "report_template.html").read_text()
page = (page.replace("{{TABLE_RESULTS}}", results_table())
        .replace("{{TABLE_TUNING}}", tuning_table())
        .replace("{{TABLE_ABL_XGB}}", ablation_table(
            HERE / "results" / "ablation_xgboost.csv", 6,
            "Ablation of the best model (XGBoost): one component removed at a time; test metrics at threshold 0.5."))
        .replace("{{TABLE_ABL_LR}}", ablation_table(
            HERE / "results" / "ablation_logreg.csv", 7,
            "Ablation of the logistic regression of the research question (C = 30, k = 0); PCA is added, not removed."))
        .replace("{{TABLE_ERRORS}}", errors_table())
        .replace("APP_URL_HERE", html.escape(APP_URL)))

built = HERE / "team26_Week4_TechnicalReport.html"
built.write_text(page)
pdf = HERE / "team26_Week4_TechnicalReport.pdf"
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                built.as_uri()], check=True, capture_output=True)
print("abstract words:", abstract_words(page))
print("written", pdf)
