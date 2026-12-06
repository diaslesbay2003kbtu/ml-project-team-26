# Deployment and submission steps for team 26 (Week 4)

Everything below needs a GitHub or Streamlit login of one of you, so it cannot be done from the project folder alone.
The app code is ready and tested: `app.py` in the repository root, `requirements.txt` (with `streamlit`), `models/`.

## 1. Put the code on GitHub (Zhassulan or Miras, who have write access)

In the repository folder `ml-project-team-26`:

```bash
git status
git add app.py requirements.txt README.md
git commit -m "add streamlit app for week 4"
git push origin week3-modelling
```

Then open a pull request into `main` and merge it, so that `main` has `app.py`, `models/` and `src/`. (You can also deploy from the branch `week3-modelling`, but `main` is safer.) Do not add `.idea/` to the commit.

## 2. Deploy on Streamlit Community Cloud (free)

1. Open https://share.streamlit.io and sign in with the GitHub account that has access to `miras-kbtu/ml-project-team-26`. If Streamlit asks for access to the repository, allow it.
2. Click "Create app" (or "New app") and choose "Deploy a public app from GitHub".
3. Repository: `miras-kbtu/ml-project-team-26`. Branch: `main`. Main file path: `app.py`.
4. Open "Advanced settings" and choose **Python 3.12** (or newer). The packages in `requirements.txt` need it.
5. Click Deploy. The first start takes about 3 to 6 minutes (it installs numpy, scikit-learn, xgboost, shap). If the log shows an error, send us the last lines.
6. Copy the public URL (it looks like `https://<name>.streamlit.app`).

If Streamlit Cloud runs out of memory (the app shows "resource limits"), use Hugging Face Spaces instead: create a Space with the Streamlit SDK, upload `app.py`, `requirements.txt`, `models/` and the `src/` folder.

## 3. Test it like the rubric says

- Open the URL in a private window and on a phone with mobile data (not your Wi-Fi). It must open without login.
- Select the three examples. Expected XGBoost probabilities: 83.5%, 28.9% and 0.2%, and a SHAP waterfall under each.
- Check "Unknown" in work class, occupation and native country. It must not crash.
- Do this again 48 hours before the presentation. Streamlit apps go to sleep after some days without visitors: open the app on the day before.

## 4. Put the URL into the report and the slides

In the folder `/Users/kaspi/Desktop/ml/week4/submission`:

```bash
# report (needs pymupdf only for checks, the build itself needs only Python 3 and Google Chrome)
python3 build_report.py /Users/kaspi/Desktop/ml/week2/submission/ml-project-team-26 https://YOUR-APP-URL

# slides
python3 build_slides.py https://YOUR-APP-URL
```

The slide builder needs `python-pptx` (`pip install python-pptx matplotlib`). To make the PDF of the slides, open `team26_Week4_Slides.pptx` in PowerPoint and choose File, Export, PDF.
Also put the URL into `README.md` of the repository.

## 5. Submit (every item is separate)

| What | File | Where |
|---|---|---|
| Technical report | `team26_Week4_TechnicalReport.pdf` | course platform |
| Deployed app URL | the public URL | course platform |
| Slides | `team26_Week4_Slides.pdf` and `team26_Week4_Slides.pptx` | course platform |

The slide rule says "use only the presentation template attached". The only file we have in `week4/` is the requirements PDF, so the slides are built in our own clean style. If the course has a pptx template, send it and the content can be moved into it.
