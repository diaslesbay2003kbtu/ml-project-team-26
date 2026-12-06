"""Charts for the slides, built from the numbers of the Week 3 notebook and results/*.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
NAVY, TEAL, ORANGE, GREY, RED = "#1F3A5F", "#2A9D8F", "#E76F51", "#9AA5B1", "#C0392B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False})


def models_chart():
    names = ["LR\nbaseline", "Random\nForest", "Gradient\nBoosting", "XGBoost", "LR + SHAP\npairs"]
    test = [0.7922, 0.8225, 0.8396, 0.8446, 0.7937]
    cv = [0.7851, 0.8090, 0.8267, 0.8294, 0.7870]
    colors = [GREY, GREY, GREY, TEAL, GREY]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars = ax.bar(names, test, color=colors, width=0.62)
    ax.scatter(names, cv, color=NAVY, zorder=3, s=46, label="5-fold CV")
    for bar, value in zip(bars, test):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.4f}", ha="center", fontsize=12,
                fontweight="bold" if value == max(test) else "normal")
    ax.set_ylim(0.74, 0.87)
    ax.set_ylabel("PR-AUC (bars: test)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "slide_models.png", dpi=200)
    plt.close(fig)


def capital_gain_chart():
    ranges = ["0", "1-3,000", "3,001-\n5,000", "5,001-\n7,000", "7,001-\n10,000", "> 10,000"]
    rate = [0.206, 0.000, 0.308, 0.461, 0.987, 0.983]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(ranges, rate, color=[GREY, ORANGE, GREY, GREY, TEAL, TEAL], width=0.64)
    for bar, value in zip(bars, rate):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.0%}", ha="center", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share earning >50K")
    ax.set_xlabel("capital gain (USD per year)")
    fig.tight_layout()
    fig.savefig(OUT / "slide_capital_gain.png", dpi=200)
    plt.close(fig)


def ablation_chart():
    def load(name):
        with open(HERE / "results" / name) as handle:
            return {r["experiment"]: float(r["PR-AUC"]) for r in csv.DictReader(handle)}

    lr = load("ablation_logreg.csv")
    full = lr["Full pipeline (LR, C = 30)"]
    labels = ["No splines", "No capital\nlog + flag", "Default C = 1", "No feature\nselection", "With PCA"]
    keys = ["No splines for age and hours", "No capital-gain/loss log and flag", "Default C = 1",
            "No feature selection (65 features)", "With PCA (90% variance)"]
    deltas = [lr[k] - full for k in keys]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bars = ax.bar(labels, deltas, color=[ORANGE if d < -0.005 else GREY for d in deltas], width=0.62)
    for bar, value in zip(bars, deltas):
        ax.text(bar.get_x() + bar.get_width() / 2, value - 0.004 if value < 0 else value + 0.001, f"{value:+.4f}",
                ha="center", va="top" if value < 0 else "bottom", fontsize=11)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-0.072, 0.01)
    ax.set_ylabel("change in test PR-AUC")
    ax.set_title("Logistic regression: remove one component", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "slide_ablation.png", dpi=200)
    plt.close(fig)


models_chart()
capital_gain_chart()
ablation_chart()
print("charts written to", OUT)
