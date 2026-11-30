import streamlit as st

from src.email_twin import CALENDAR, DEMO_TODAY, EMAILS, analyze
from src.ui import chip, esc, header, tone_for

header("Page 7", "Email twin (concept)",
       "Extending the twin to professional email: triage, urgency, and a draft Sean must approve.")
st.markdown('<div class="banner">⚠ Prototype — illustrative sample emails, not trained on real data. '
            "All senders and organizations are fictional; features and decisions come from transparent rules.</div>",
            unsafe_allow_html=True)

DECISION_TONE = {"Reply-Accept": "teal", "Reply-Decline": "rose", "Reply-Delay": "amber",
                 "Reply-Clarify": "", "No reply needed": "slate"}

inbox, detail = st.columns([1, 2.2], gap="large")
with inbox:
    st.markdown("**Inbox**")
    labels = {e["id"]: f"{e['from_name']} — {e['subject']}" for e in EMAILS}
    chosen = st.radio("Inbox", list(labels), format_func=lambda i: labels[i], label_visibility="collapsed")
    st.markdown("**Sean's calendar (mock)**")
    for off, what in CALENDAR.items():
        day = DEMO_TODAY.fromordinal(DEMO_TODAY.toordinal() + off).strftime("%a %b %d")
        st.markdown(f"<span class='muted'>{day} · {esc(what)}</span>", unsafe_allow_html=True)

email = next(e for e in EMAILS if e["id"] == chosen)
a = analyze(email)

with detail:
    st.markdown(f"""<div class="email-card">
      <div style="font-size:1.15rem;font-weight:700">{esc(email['subject'])}</div>
      <div class="email-meta">{esc(email['from_name'])} &lt;{esc(email['from_addr'])}&gt; · {esc(email['received'])}</div>
      <div class="email-body">{esc(email['body'])}</div></div>""", unsafe_allow_html=True)

    st.markdown("##### Extracted features")
    feats = [chip(f"Sender role: {a.sender_role}", "slate")]
    feats += [chip(f"Urgency word: {w}", "amber") for w in a.urgency_hits] or [chip("No urgency words", "slate")]
    feats += [chip(f"Deadline: {d['text']} ({d['date']})", "rose") for d in a.deadlines] or [chip("No deadline", "slate")]
    feats += [chip(f"Request: “{r}”") for r in a.requests] or [chip("No request phrase", "slate")]
    feats += [chip(f"Calendar: {n}", "teal") for n in a.calendar_notes]
    st.markdown(" ".join(feats), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Predicted decision**<br>{chip(a.decision, DECISION_TONE[a.decision])}", unsafe_allow_html=True)
    c2.markdown(f"**Urgency**<br>{chip(a.urgency, tone_for(a.urgency))}", unsafe_allow_html=True)
    c3.markdown(f"**Tone**<br>{chip(a.tone, 'slate')}", unsafe_allow_html=True)
    st.caption(f"Rule fired: {a.rule}")

    st.markdown("##### Draft — requires Sean's approval")
    state_key = f"draft_{email['id']}"
    status_key = f"status_{email['id']}"
    st.session_state.setdefault(state_key, a.draft)
    st.session_state.setdefault(status_key, "pending")
    editing = st.session_state.get(f"edit_{email['id']}", False)

    if st.session_state[status_key] == "discarded":
        st.info("Draft discarded. Nothing was sent.")
        if st.button("Restore draft"):
            st.session_state[status_key] = "pending"
            st.session_state[state_key] = a.draft
            st.rerun()
    else:
        st.text_area("Draft", key=state_key, height=200, disabled=not editing, label_visibility="collapsed")
        b1, b2, b3, _ = st.columns([1, 1, 1, 2])
        if b1.button("Approve", type="primary", icon=":material/check:", disabled=a.decision == "No reply needed"):
            st.session_state[status_key] = "approved"
            st.session_state[f"edit_{email['id']}"] = False
        if b2.button("Done editing" if editing else "Edit", icon=":material/edit:"):
            st.session_state[f"edit_{email['id']}"] = not editing
            st.rerun()
        if b3.button("Discard", icon=":material/delete:"):
            st.session_state[status_key] = "discarded"
            st.rerun()
        if st.session_state[status_key] == "approved":
            st.success("Approved and saved to Drafts. This prototype never sends email — Sean sends it himself.")

st.divider()
st.subheader("How we'd build it for real")
c1, c2, c3, c4 = st.columns(4)
c1.markdown('<div class="card soft"><h4>1 · Collect</h4><p>60–150 real emails Sean received and how he handled '
            'them, anonymized (names, addresses, course codes removed) with consent.</p></div>', unsafe_allow_html=True)
c2.markdown('<div class="card soft"><h4>2 · Label</h4><p>Decision (Accept / Decline / Clarify / Delay / No reply), '
            'urgency, and Sean\'s actual reply for each email.</p></div>', unsafe_allow_html=True)
c3.markdown('<div class="card soft"><h4>3 · Same pipeline</h4><p>TF-IDF of subject + body, one-hot sender role, '
            'deadline features → classifiers; retrieval over his real past replies for the draft.</p></div>',
            unsafe_allow_html=True)
c4.markdown('<div class="card soft"><h4>4 · Evaluate</h4><p>Stratified cross-validation, macro-F1 vs a '
            'majority baseline, confusion matrices — and a human approves every draft.</p></div>',
            unsafe_allow_html=True)
