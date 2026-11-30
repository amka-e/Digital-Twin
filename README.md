# Text Twin Lab — ITEC 4310 Applied AI

A **non-generative** digital twin of Sean. It predicts how he responds to a message (Decision, Communication
Style, Response Length, Conversation Continuation) using classic scikit-learn classifiers, then **retrieves**
one of his real past replies using TF-IDF cosine similarity. It also includes a rule-based **Email twin**
concept built on fictional sample emails.

## Project layout
```
streamlit_app.py          entry point (8-page st.navigation app)
app_pages/                1_home … 8_method
src/data.py               loading, cleaning, cleaning log, feature derivation
src/models.py             preprocessing, model grid, CV, selection, explainability
src/twin.py               TwinEngine: classify + retrieve
src/email_twin.py         email concept (rules + templates, fictional emails)
src/ui.py                 theme CSS, cached loaders, Plotly charts
src/report.py             writes RESULTS.md
scripts/train.py          train everything from the command line
scripts/export_assets.py  slide-ready PNGs → presentation_assets/
data/                     Digital_Twin_Dataset_1.xlsx
models/                   saved models (*.joblib) + metrics.json
```

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py            # ~1 minute; writes models/ and RESULTS.md
python scripts/export_assets.py    # optional: PNGs for the slides
streamlit run streamlit_app.py
```
All randomness uses seed 42, so retraining gives the same results.

## Deploy to Streamlit Community Cloud
1. Push this folder to a GitHub repository **including `models/` and `data/`** (so the app works without
   retraining on first load). Use a **private** repo if the dataset shouldn't be public — it contains
   messages from Sean's friends.
2. Go to <https://share.streamlit.io>, click **Create app**, pick the repo/branch, main file `streamlit_app.py`.
3. Deploy. To limit who can open it, use the app's **Share** settings (invite viewers by email).

The *Retrain all models* button works on Cloud too (~1–2 min); retrained files last until the app restarts.

## Method in one paragraph
Features: one-hot categoricals (Relationship, Invitation Type, Time, Status, Context), scaled numeric features
(log event size, log cost, has-cost flag, ordinal Hype/Importance) and TF-IDF of the incoming message (word
1–2-grams + char 3–5-grams). Per target we compare a majority baseline, Logistic Regression, Linear SVM,
Random Forest, Complement NB and Gradient Boosting (balanced class weights), choose by stratified 5-fold CV
macro-F1 on a 75% train split, and report once on the 25% held-out test split. See `RESULTS.md`.
