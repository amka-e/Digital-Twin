import streamlit as st

from src.ui import get_data, get_metrics, header

header("ITEC 4310 · Applied AI", "Text Twin Lab",
       "A digital twin of Sean that predicts how he responds to messages from people he knows — "
       "Analytical AI decides what he'd say; his real replies are retrieved, and GenAI only puts the decision into "
       "words.")

df, _ = get_data()
metrics = get_metrics()

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="card"><div class="kpi">{len(df)}</div><div class="kpi-label">real message → reply pairs</div></div>',
            unsafe_allow_html=True)
c2.markdown('<div class="card"><div class="kpi">4</div><div class="kpi-label">behaviours predicted</div></div>',
            unsafe_allow_html=True)
c3.markdown('<div class="card"><div class="kpi">6</div><div class="kpi-label">model families compared per target</div></div>',
            unsafe_allow_html=True)
if metrics:
    dec = metrics["targets"]["decision"]["test"]
    c4.markdown(f'<div class="card"><div class="kpi">{dec["macro_f1"]:.2f}</div>'
                f'<div class="kpi-label">Decision macro-F1 on held-out test (baseline {dec["baseline_macro_f1"]:.2f})</div></div>',
                unsafe_allow_html=True)
else:
    c4.markdown('<div class="card"><div class="kpi">—</div><div class="kpi-label">train models to see scores</div></div>',
                unsafe_allow_html=True)

st.subheader("How the twin thinks")
st.markdown("""
<div class="pipeline">
  <div class="pipe-step"><b>1 · Message Type</b><span>Invitation, request, question — or a statement, banter, greeting? Classifier + rule fallback; only the message is required</span></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-step"><b>2 · Features</b><span>TF-IDF of the message · optional context (one-hot / scaled, 'Unknown' allowed)</span></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-step"><b>3 · Routed classifiers</b><span>Invites → Decision; statements → Reaction · plus Style, Length, Continuation (text-only model if no context)</span></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-step"><b>4 · Retrieval</b><span>Sean's real replies with the same type + decision/reaction, ranked by similarity, style &amp; length</span></div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-step"><b>5 · Twin's reply</b><span>Sean's best-matching real reply + a GenAI-worded reply that follows the predictions, checked by the analytics</span></div>
</div>
""", unsafe_allow_html=True)

a, b, c = st.columns(3)
a.markdown('<div class="card soft"><h4>Analytics decide, GenAI words</h4><p>Every decision (Accept/Reject, '
           'reaction, style, length, continuation) comes from a trained classifier. GenAI only phrases a reply that '
           'must follow those decisions — and the analytics check it afterwards.</p></div>', unsafe_allow_html=True)
b.markdown('<div class="card soft"><h4>Measured honestly</h4><p>Stratified 5-fold cross-validation for model choice, '
           'a held-out test split for final scores, and a majority-class baseline to beat.</p></div>', unsafe_allow_html=True)
c.markdown('<div class="card soft"><h4>Explainable</h4><p>Top words per class from logistic-regression weights, '
           'and permutation importance from the random forest.</p></div>', unsafe_allow_html=True)

st.subheader("Demo path")
st.markdown("""
1. **Dataset** — what we collected and how we cleaned it
2. **Results** — every model vs. the baseline, confusion matrices, top features
3. **Predict & compare** — type a message, or test on a held-out row against Sean's real reply
4. **Notification demo** — the twin as a phone assistant
5. **Email twin** — the professional-setting concept
""")

st.subheader("Team")
st.markdown("Team member 1 · Team member 2 · Team member 3 · Team member 4 &nbsp;&nbsp;"
            '<span class="muted">(replace with your names)</span>', unsafe_allow_html=True)
