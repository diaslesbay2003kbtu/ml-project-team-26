"""Builds team26_Week4_Slides.pptx (16:9, 11 slides, speaker notes) for the 8-minute presentation.

Usage: python build_slides.py [public_app_url]
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
APP_URL = sys.argv[1] if len(sys.argv) > 1 else "[public app URL]"
REPO_URL = "github.com/miras-kbtu/ml-project-team-26"

NAVY, TEAL, ORANGE = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0xE7, 0x6F, 0x51)
INK, MUTED, LIGHT = RGBColor(0x22, 0x2B, 0x36), RGBColor(0x6B, 0x77, 0x85), RGBColor(0xF1, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
BLANK = deck.slide_layouts[6]


def text(slide, x, y, w, h, content, size=20, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    lines = content if isinstance(content, list) else [content]
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(8)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(size), bold, color, "Calibri"
    return box


def bullets(slide, x, y, w, h, items, size=20):
    return text(slide, x, y, w, h, ["•  " + item for item in items], size=size)


def card(slide, x, y, w, h, headline, caption, color=TEAL):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.fill.background()
    shape.adjustments[0] = 0.08
    text(slide, x + 0.15, y + 0.1, w - 0.3, h * 0.55, headline, size=30, bold=True, color=color,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.15, y + h * 0.58, w - 0.3, h * 0.4, caption, size=14, color=MUTED)


def new_slide(title, speaker=None, notes=""):
    slide = deck.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, deck.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    text(slide, 0.6, 0.3, 11.2, 1.0, title, size=30, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    if speaker:
        text(slide, 11.6, 0.4, 1.4, 0.4, speaker, size=13, color=MUTED, align=PP_ALIGN.RIGHT)
    text(slide, 0.6, 7.0, 9, 0.35, "Team 26  |  KBTU MSc Machine Learning  |  UCI Adult income", size=11, color=MUTED)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def picture(slide, name, x, y, w=None, h=None):
    kwargs = {"width": Inches(w)} if w else {"height": Inches(h)}
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kwargs)


# 1 Title
slide = deck.slides.add_slide(BLANK)
background = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, deck.slide_width, deck.slide_height)
background.fill.solid()
background.fill.fore_color.rgb = NAVY
background.line.fill.background()
text(slide, 0.9, 1.6, 11.5, 2.2, "How many interactions does logistic regression need to match XGBoost?", size=42,
     bold=True, color=WHITE)
text(slide, 0.9, 3.9, 11.5, 0.8, "SHAP-ranked pairwise interactions on the UCI Adult income data", size=24,
     color=RGBColor(0xBF, 0xD7, 0xEA))
text(slide, 0.9, 5.1, 11.5, 1.4, ["Team 26: Miras Shaltayev (Feature Engineer), Zhassulan Kainazarov (Modelling & "
                                  "Deployment), Dias Lesbay (Report Lead)",
                                  "KBTU MSc Machine Learning, December 2026"], size=18, color=WHITE)
slide.notes_slide.notes_text_frame.text = (
    "[DIAS, 0:05] Hello, we are team 26. Our project asks how much an interpretable model can learn from an "
    "opaque one.")

# 2 Research question
slide = new_slide("Research question: can a few pairs make a readable model as good as XGBoost?", "Dias",
                  "[DIAS, 0:50] Imagine a bank rejects your loan. You have the right to ask why. Logistic regression "
                  "can answer, because every feature adds a fixed amount to the decision. But it is additive: it "
                  "cannot see that education matters differently for married and unmarried people. Tree models such "
                  "as XGBoost see this, but nobody can read them. So our question: how many pairwise interactions, "
                  "chosen by XGBoost's own SHAP interaction scores, does a logistic regression need to come within "
                  "0.01 PR-AUC of XGBoost? We expected five or fewer. We test it on 48,790 census records, where 24 "
                  "percent of people earn more than 50 thousand dollars.")
text(slide, 0.6, 1.5, 7.3, 1.7, "How many pairwise interactions, ranked by XGBoost SHAP interaction values, does a "
                                "logistic regression need to come within 0.01 PR-AUC of a tuned XGBoost?", size=24,
     bold=True, color=INK)
bullets(slide, 0.6, 3.5, 7.3, 3.2, [
    "Credit, benefits, hiring: people have a right to know why",
    "Logistic regression is readable but additive, XGBoost is accurate but opaque",
    "Our hypothesis: k ≤ 5 pairs are enough",
    "“Within 0.01” = upper end of the 95% bootstrap CI of the test gap < 0.01"], size=19)
card(slide, 8.5, 1.6, 4.2, 1.7, "48,790", "people in the UCI Adult census data")
card(slide, 8.5, 3.5, 4.2, 1.7, "24%", "earn more than 50K, so we use PR-AUC", ORANGE)
card(slide, 8.5, 5.4, 4.2, 1.3, "12 features", "age, education, marital status, …")

# 3 Data and feature engineering
slide = new_slide("Key insight from the data: capital gain is not a straight line", "Miras",
                  "[MIRAS, 1:15] Our key insight comes from the data, not from the model. Look at capital gain: among "
                  "people with gains of 1 to 3 thousand dollars, nobody earns more than 50K, and above 7 thousand "
                  "dollars, 98 to 99 percent do. A straight line in a logistic regression cannot follow that. So we "
                  "engineered the features: a log and a zero-flag for capital gain, splines for age and hours, "
                  "because income rises and then flattens with age, and an explicit Unknown category, because "
                  "missing values carry information: people with a missing value earn more than 50K in only 13 "
                  "percent of cases against 25 percent. Everything sits inside a Pipeline, so nothing leaks. "
                  "Cross-validated PR-AUC went from 0.762 to 0.785, and an L1 selector keeps 53 of the 65 columns "
                  "at no cost.")
picture(slide, "slide_capital_gain.png", 0.5, 1.5, w=6.9)
bullets(slide, 7.7, 1.6, 5.2, 4.8, [
    "Log + zero flag for capital gain and loss: +0.0095",
    "Splines for age and hours: +0.0086 and +0.0053",
    "Unknown level for missing values (people with a missing value: 13% earn >50K vs 25%)",
    "Everything inside a Pipeline: no leakage",
    "CV PR-AUC 0.7621 → 0.7851, 65 columns → 53 after L1"], size=18)

# 4 Pipeline and models
slide = new_slide("One Pipeline, five models, one protocol", "Zhassulan",
                  "[ZHASSULAN, 0:25] Everything runs in one Pipeline: the same preprocessing, the same five "
                  "stratified folds, tuning inside the folds, and the test set touched only once. We compare five "
                  "models: a logistic regression baseline, a random forest, gradient boosting, XGBoost with early "
                  "stopping, and our logistic regression with SHAP-ranked pairs.")
steps = ["Imputer\nUnknown level", "Encode & scale\nsplines, log + flag", "L1 selector\n53 features", "Model"]
for index, label in enumerate(steps):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7 + index * 3.1), Inches(1.7), Inches(2.7),
                                 Inches(1.2))
    box.fill.solid()
    box.fill.fore_color.rgb = TEAL if index == 3 else NAVY
    box.line.fill.background()
    frame = box.text_frame
    frame.text = label
    for paragraph in frame.paragraphs:
        paragraph.alignment = PP_ALIGN.CENTER
        for run in paragraph.runs:
            run.font.size, run.font.color.rgb, run.font.bold = Pt(17), WHITE, True
bullets(slide, 0.7, 3.4, 6.0, 3.4, [
    "Logistic Regression: baseline, default parameters",
    "Random Forest and Gradient Boosting: tuned",
    "XGBoost: tuned, early stopping (536 trees)",
    "LR + top-k SHAP pairs: our research model"], size=20)
bullets(slide, 7.0, 3.4, 5.8, 3.4, [
    "StratifiedKFold(5) in every search",
    "Tuning inside the Pipeline, before/after reported",
    "Test set used once, 9,758 people",
    "Main metric PR-AUC, plus F1, MCC, ROC-AUC"], size=20)

# 5 Model comparison
slide = new_slide("XGBoost is the best model: +0.052 PR-AUC over the baseline", "Zhassulan",
                  "[ZHASSULAN, 0:35] XGBoost wins. Its test PR-AUC is 0.8446 against 0.7922 for the baseline, an "
                  "improvement of 0.052, and the confidence interval of this gap is 0.045 to 0.060. Gradient boosting "
                  "is within 0.01 of XGBoost, so the gap to a tree ensemble is real but not huge. The two logistic "
                  "regressions are far behind.")
picture(slide, "slide_models.png", 0.5, 1.4, w=8.0)
card(slide, 8.9, 1.6, 3.9, 1.6, "0.8446", "XGBoost test PR-AUC (CV 0.8294)")
card(slide, 8.9, 3.4, 3.9, 1.6, "+0.052", "over the baseline, 95% CI 0.045 to 0.060", ORANGE)
card(slide, 8.9, 5.2, 3.9, 1.4, "0.0050", "gradient boosting gap to XGBoost")

# 6 Research answer
slide = new_slide("Answer: no k up to 20 gets within 0.01, so k ≤ 5 is rejected", "Zhassulan",
                  "[ZHASSULAN, 0:25] Now the research question. We added up to 20 SHAP-ranked pairs. The grid "
                  "search actually picked zero pairs. The test gap stays at about 0.05, and its upper confidence "
                  "bound never drops below 0.0575. Random pairs work just as well as SHAP pairs. So our hypothesis, "
                  "k at most five, is rejected.")
picture(slide, "k_curve.png", 0.5, 1.4, w=7.4)
bullets(slide, 8.2, 1.6, 4.7, 4.8, [
    "Grid search picks k = 0 (C = 30)",
    "Test gap to XGBoost stays ≈ 0.05 for every k",
    "Upper CI end 0.0575 to 0.0592, target is < 0.01",
    "Random pairs are as good as SHAP pairs",
    "Gradient boosting is within 0.01"], size=19)

# 7 Ablation
slide = new_slide("Ablation: where does the gap live? In single features, not in pairs", "Miras",
                  "[MIRAS, 0:50] To see what matters, we removed one component at a time. For logistic regression, "
                  "removing the splines costs 0.010, removing the capital-gain features costs 0.008, and adding PCA "
                  "is a disaster: minus 0.059. For XGBoost the only thing that matters is tuning, minus 0.004, "
                  "because trees find these shapes themselves. When we diagnose the gap, splines plus capital gain "
                  "as categories close 55 percent of it, and pairs close none. The gap lives in the shape of single "
                  "features, not in interactions.")
picture(slide, "slide_ablation.png", 0.5, 1.4, w=7.4)
bullets(slide, 8.2, 1.6, 4.7, 4.8, [
    "Logistic regression needs the engineered features",
    "XGBoost: only tuning matters (−0.0042)",
    "PCA hurts: −0.0588",
    "Splines + capital gain as categories close 55% of the gap, pairs close 0%"], size=19)

# 8 SHAP
slide = new_slide("SHAP in plain English: what drives the model, and one miss", "Dias",
                  "[DIAS, 0:55] SHAP explains the best model. Marital status, age, capital gain and education drive "
                  "the predictions: a married person is pushed up, the young are pushed down, and large capital "
                  "gains push strongly up. Here is one case: a married woman, 32, with a clerical job, earns more "
                  "than 50K, but the model says 29 percent. Marriage and being a wife push up, but her job type, no "
                  "capital gain and her age keep her below one half, because only 14 percent of clerks earn more "
                  "than 50K. This is the typical failure: a high income with an ordinary profile. And we must say "
                  "it: the model also uses sex and race, which reflects the 1994 data.")
picture(slide, "shap_beeswarm.png", 0.5, 1.35, h=3.95)
picture(slide, "shap_waterfall_wrong.png", 6.7, 1.35, h=3.95)
text(slide, 0.5, 5.6, 12.3, 1.3, [
    "Left: marital status, age, capital gain and education drive predictions.   Right: a married clerk who earns >50K "
    "gets only 29%: marriage pushes up, job type, no capital gain and age keep her below 50%."], size=17,
     color=INK)

# 9 Live demo
slide = new_slide("Live demo", "Zhassulan",
                  "[ZHASSULAN, 1:30] Let us open the live app. Example one is a 40-year-old married professional: "
                  "XGBoost gives 83 percent, and the waterfall shows education first, then marriage. Now example "
                  "two, the married clerk: 29 percent, the model misses her, and the waterfall shows why. Let us "
                  "change something live: set education to HS-grad for the first person and the probability falls "
                  "to 35 percent; for the clerk set capital gain to 8,000 and it jumps to 99.8 percent. The "
                  "logistic regression next to it gives similar numbers but cannot follow capital gain as sharply.")
text(slide, 0.6, 1.4, 12, 0.9, APP_URL, size=28, bold=True, color=TEAL)
text(slide, 0.6, 2.5, 7.4, 4.3, [
    "1. Example 1, high-income profile: 83.5%",
    "2. Change education to HS-grad: 35.3%",
    "3. Example 2, married clerk: 28.9% (the model misses her)",
    "4. Set capital gain to 8,000: 99.8%",
    "5. Read the SHAP waterfall aloud: red up, blue down"], size=20)
card(slide, 8.5, 2.5, 4.2, 1.5, "12 fields", "input form, Unknown allowed")
card(slide, 8.5, 4.2, 4.2, 1.5, "SHAP", "waterfall, one bar per feature", ORANGE)
text(slide, 8.5, 5.9, 4.4, 0.9, "Backup: demo_backup.html (offline copy)", size=14, color=MUTED)

# 10 Limits and future work
slide = new_slide("Limits, and what we would do next", "Dias",
                  "[DIAS, 0:45] The limits. The data are from 1994. The model misses about a third of high earners, "
                  "and its recall is 0.56 for women against 0.70 for men. We have one train-test split. For future "
                  "work we would replace the product terms by shape functions for the pairs, as in explainable "
                  "boosting machines, and test capital gain as categories in the main Pipeline. With more data we "
                  "would want employer, experience and household information, and repeated cross-validation. Thank "
                  "you, we are happy to take your questions.")
bullets(slide, 0.6, 1.5, 6.2, 5.2, [
    "1994 US census data, not for real decisions",
    "Misses ≈ 1/3 of high earners (recall 0.68)",
    "Recall 0.56 for women vs 0.70 for men",
    "One split, no repeated CV, uncalibrated"], size=21)
text(slide, 7.2, 1.5, 5.6, 0.5, "Next", size=22, bold=True, color=TEAL)
bullets(slide, 7.2, 2.1, 5.6, 4.6, [
    "Shape functions per pair (GA2M / EBM), same folds",
    "Capital gain as categories in the main Pipeline",
    "With more data: employer, experience, household"], size=21)

# 11 Q&A
slide = deck.slides.add_slide(BLANK)
background = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, deck.slide_width, deck.slide_height)
background.fill.solid()
background.fill.fore_color.rgb = NAVY
background.line.fill.background()
text(slide, 0.9, 2.2, 11.5, 1.2, "Thank you. Questions?", size=48, bold=True, color=WHITE)
text(slide, 0.9, 3.8, 11.5, 2.2, [f"Live app: {APP_URL}", f"Code and report: {REPO_URL}",
                                  "Miras Shaltayev  |  Zhassulan Kainazarov  |  Dias Lesbay"], size=22,
     color=RGBColor(0xBF, 0xD7, 0xEA))
slide.notes_slide.notes_text_frame.text = "Q&A, 5 minutes. Any member may be asked about any part. See presentation_script.md."

target = HERE / "team26_Week4_Slides.pptx"
deck.save(target)
print("saved", target, "slides:", len(deck.slides))
