import streamlit as st

from src.ui import header

header("Page 8", "Method & definitions", "Plain-language explanations of every technique in the twin.")

st.markdown("""
<div class="card soft"><h4>Why this is non-generative AI</h4>
<p>A generative model (like a chatbot) writes new text word by word. Our twin never does that. It only
<b>classifies</b> (picks one label from a fixed list, e.g. Accept / Reject / Delay) and <b>retrieves</b>
(looks up the most similar real reply Sean already sent). Every sentence it shows was written by Sean.</p></div>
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
