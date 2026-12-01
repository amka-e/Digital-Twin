import streamlit as st

from src.ui import header

header("Page 8", "Method & definitions", "Plain-language explanations of every technique in the twin.")

st.markdown("""
<div class="card soft"><h4>Analytical AI decides, GenAI only words it</h4>
<p>The core of the twin is <b>analytical AI</b>: classifiers decide the Message Type, Decision or Reaction,
Communication Style, Response Length and Conversation Continuation, and retrieval finds Sean's real replies
to similar messages. A <b>generative model (OpenAI or Claude, whichever key is set)</b> is used only as a wording tool: it receives those
decisions as hard constraints plus Sean's real replies as examples, and writes one reply that answers what
the sender said. It never decides anything. Afterwards the analytics check the wording (length bucket,
continuation, no invented times). Without an API key the twin still works — you get the retrieved reply
and can see the exact prompt the analytics would send.</p></div>
""", unsafe_allow_html=True)
st.write("")

TERMS = {
    "TF-IDF (term frequency – inverse document frequency)":
        "Turns a message into numbers. Each word (or short chunk of characters) gets a weight: high if it appears "
        "in this message but is rare across all messages, low if it's everywhere (like 'the'). We use single words, "
        "word pairs ('come tonight') and 3–5-character chunks, which handle slang and typos like 'tmrw' or 'sooo'.",
    "One-hot encoding":
        "Turns a category into yes/no columns. Relationship = 'Best Friend' becomes Best Friend = 1 and every other "
        "relationship = 0. Categories seen fewer than 3 times share one 'rare' column.",
    "Ordinal encoding & scaling":
        "Ordered labels become numbers (Low = 0 … Critically High = 4). Cost and event size are log-transformed so "
        "one 3,000-person event doesn't dominate, then scaled to 0–1.",
    "Majority-class baseline":
        "A 'model' that always predicts the most common answer (e.g. always Accept). Any real model has to beat it.",
    "Logistic Regression":
        "Learns one weight per feature and adds them up to score each class. Its weights are readable, so we use it "
        "to show which words push toward Accept vs Reject.",
    "Linear SVM (support vector machine)":
        "Also a weighted sum, but trained to leave the widest possible margin between classes. Strong on text.",
    "Random Forest":
        "Hundreds of decision trees, each trained on a random sample of rows and features; they vote.",
    "Complement Naive Bayes":
        "Uses word counts and probability rules, assuming words are independent. Fast, and the 'complement' version "
        "is designed for imbalanced classes.",
    "Gradient Boosting":
        "Builds small trees one after another, each fixing the mistakes of the previous ones.",
    "class_weight = 'balanced'":
        "Makes mistakes on rare classes (Delay, Formal, Long) cost more during training, so the model can't just "
        "ignore them.",
    "Stratified 5-fold cross-validation":
        "Split the training data into 5 parts with the same class mix in each. Train on 4, test on 1, rotate 5 times, "
        "average. Used to pick the best model and hyperparameters. A separate 25% test split is only used once, at the end.",
    "Accuracy vs macro-F1":
        "Accuracy = % of predictions that are right. F1 for a class balances precision and recall. Macro-F1 averages F1 "
        "over classes equally, so the rare classes count as much as the common one — the honest metric for imbalanced data.",
    "Precision & recall":
        "Precision: when the twin says 'Reject', how often is Sean really rejecting? Recall: of all Sean's rejections, "
        "how many did the twin catch?",
    "Confusion matrix":
        "A grid of actual (rows) vs predicted (columns). The diagonal is correct; off-diagonal cells show which classes "
        "get mixed up.",
    "Permutation importance":
        "Shuffle one input column (e.g. Status) and see how much the score drops. A big drop means the model relies on it.",
    "Step 1 — Message Type and routing":
        "Every message is first sorted into one of seven types: Invitation, Request/Favor, Question (asking for "
        "information), Statement-News, Statement-Emotional (venting or excited), Banter/Joke, Greeting/Check-in. "
        "Invitations, requests and questions go to the Decision model (Accept / Reject / Delay). Statements, banter "
        "and greetings can't be 'accepted', so Decision shows N/A and they get a Reaction instead. Style, Response "
        "Length and Conversation Continuation are predicted for every type.",
    "Message Type classifier + rule-based fallback":
        "A text-only classifier (TF-IDF words + characters, Logistic Regression vs Linear SVM, chosen by CV) predicts "
        "the type. It only learns types with at least 8 labeled rows — in Sean's data that is Invitation and "
        "Request/Favor. Transparent rules (question marks, wh-words, 'wanna'/'let's'/'can you', emotion words, "
        "emojis) decide instead when the classifier is less than 60% confident, or when the rules find a type the "
        "classifier never learned (e.g. a statement). The app always shows which one decided and why.",
    "Reaction (statements only)":
        "Hype, Sympathy, Ask Follow-up, Tease, Agree/Opinion or Short Acknowledge. Sean's dataset has no real replies "
        "to statements, so this is rule-based for now (sad words → Sympathy, exciting news → Hype, opinion words → "
        "Agree/Opinion, banter → Tease, an unfinished story → Ask Follow-up). Once data/statements_template.csv has "
        "30+ real rows in at least two reaction classes, a trained classifier takes over.",
    "Optional context: 'Unknown'":
        "Only the message is required. Any context field can be Unknown: categories become an 'Unknown' value, "
        "numbers become missing and are filled with the median plus a 'was missing' flag.",
    "Context dropout (training trick)":
        "During training every row is duplicated and, in the copy, each context field is hidden (set to Unknown) "
        "with probability 0.4 (fixed seed). The model learns to rely on the message when context is missing "
        "instead of panicking. It is applied only to the training folds, never to the rows used for scoring.",
    "Text-only model vs full model":
        "For every target we train two models: a full model (message + context, with dropout) and a text-only "
        "model (message only). If you leave every context field Unknown, the twin uses the text-only model; "
        "otherwise the full model. The badge 'Predicted from: text only / text + context' shows which. The "
        "Results page compares both against the baseline, with context given and with context hidden.",
    "Reply retrieval: pool + ranking":
        "The pool is Sean's real replies with the same Message Type and the same Decision (or Reaction). If that "
        "pool has fewer than 3 replies it is widened (same Decision only, then the whole corpus) and the app says "
        "so; for statements this always happens today because there are no real statement replies yet. Inside "
        "the pool each reply gets a score: message similarity + context "
        "match (same invite type, context, status, time) + bonus if its style/length equal the predicted ones + "
        "bonus for the same relationship group − a penalty for 'too specific' replies, i.e. rare words from "
        "another conversation that the new message doesn't mention. The weights were tuned on training rows and "
        "checked on held-out rows (see Results).",
    "Cosine-similarity retrieval":
        "Each incoming message is a TF-IDF vector. Cosine similarity measures the angle between two vectors: 1 = same "
        "words, 0 = nothing in common. We find past messages most similar to the new one — among those where Sean made "
        "the predicted Decision, preferring the same relationship group — and return his reply to them.",
}
for term, text in TERMS.items():
    with st.expander(term):
        st.write(text)

st.subheader("Limitations")
st.markdown("""
- **One person, small sample.** 290 messages from Sean; rare classes have only 11–27 examples. Scores vary between splits.
- **Label subjectivity.** Style, length and continuation were labeled by hand; Friendly vs Direct is a judgment call.
- **No real statement replies yet.** The dataset is ~86% invitations; statements get a rule-based Reaction and a low-confidence reply borrowed from other situations until Sean's real statement replies are added (README explains how; target 80–150 rows).
- **Message Type labels come from rules.** The classifier mostly learns to imitate them until someone hand-corrects data/message_types_for_review.csv.
- **Retrieval can only reuse the past.** A message unlike anything in the data gets the closest — possibly awkward — old reply.
- **Context is simplified.** Real decisions depend on mood, history and plans the spreadsheet can't capture.
""")
st.subheader("Ethics")
st.markdown("""
- **Consent of friends.** Incoming messages were written by Sean's friends; they should know and agree, and names should be removed before sharing.
- **Gender not used.** The dataset records the sender's gender, but we exclude it as a feature.
- **Impersonation risk.** A twin that answers *as* someone must never send on its own. Every reply here is a suggestion.
- **Human approval for email.** Professional emails carry real consequences, so the email twin only drafts; Sean approves, edits or discards.
""")
