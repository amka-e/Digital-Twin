# Text Twin Lab — ITEC 4310 Applied AI

A digital twin of Sean. **Analytical AI** (scikit-learn classifiers) predicts how he responds to a message
(Message Type, Decision or Reaction, Communication Style, Response Length, Conversation Continuation) and
**retrieves** his real past replies with TF-IDF cosine similarity. A **GenAI wording layer** (Claude) then
phrases a reply that must follow those predictions; it decides nothing itself. It also includes a rule-based **Email twin**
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

## GenAI wording layer (optional)
`src/genai_reply.py` sends Claude the analytical decisions (as hard constraints), the known context, a
style profile measured from Sean's 290 replies, and his real replies to similar messages; Claude returns one
reply. The app then checks the wording (length bucket, continuation, no invented times) and shows the full
prompt. Without a key everything else still works.

Works with either provider; Claude is used if both keys are set.

| Provider | Secret | Model |
|---|---|---|
| OpenAI | `OPENAI_API_KEY = "sk-..."` | `gpt-5.4-mini` by default; set `OPENAI_MODEL = "..."` to use another model your account has |
| Anthropic | `ANTHROPIC_API_KEY = "sk-ant-..."` | `claude-opus-5-5`, low effort, with server-side refusal fallback |

- Streamlit Community Cloud: App → Settings → **Secrets**, paste the line(s) from the table.
- Local: set the same names as environment variables before `streamlit run streamlit_app.py`.
- Never commit a key (`.streamlit/secrets.toml` is git-ignored). Each reply is one API call
  (~1–2k input tokens); results are cached per prompt in the session.
- Course note: the professor's rule says the AI engine must not be generative. Here the engine (all
  decisions) is analytical and GenAI is only the wording tool — confirm with the professor that this is OK.

## Adding Sean's real statement replies
The original 290 messages are almost all invitations and requests, so the twin has **no real replies to
statements** ("I failed my midterm", "bro guess what happened", "that movie was mid"). Until they exist,
statements get a rule-based Reaction and the closest reply Sean sent to some other message, shown with a
low-confidence warning. We never invent Sean replies.

To fix this, collect real ones in `data/statements_template.csv` (target **80–150 rows**):
1. Ask Sean (with consent) for statements friends sent him and what he actually replied. **Anonymize**:
   remove names, @handles, phone numbers, course codes that identify people.
2. Add one row per message. Copy the column format of the example rows (`Example = yes`; those are ignored).
   - `Incoming Msg`: the friend's statement. `Actual Res Msg`: Sean's real reply, word for word.
   - `Message Type`: `Statement-News`, `Statement-Emotional`, `Banter/Joke` or `Greeting/Check-in`.
   - `Reaction`: `Hype`, `Sympathy`, `Ask Follow-up`, `Tease`, `Agree/Opinion` or `Short Acknowledge`.
   - `Decision`: `N/A`. Context columns may be left blank (treated as Unknown). Use Ids from 10011 up.
   - Leave `Example` empty for real rows.
3. Retrain (`python scripts/train.py` or the Train page). Real rows are merged into the dataset
   automatically. A trained Reaction model replaces the rules once at least two Reaction classes have
   **30+ rows** each; until then the app says Reaction is rule-based.

## Correcting Message Types
`python scripts/label_message_types.py` writes `data/message_types_for_review.csv` (rule label + the cue
that fired, for every row) and prints the counts per type. Type a corrected value into `Corrected Type`
for any wrong row; corrections override the rules in training and survive re-running the script.
