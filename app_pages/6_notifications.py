import hashlib

import numpy as np
import streamlit as st

from src.genai_reply import api_key, build_prompt, generate
from src.ui import esc, header, require_models

header("Page 6", "Notification demo",
       "What the twin would look like as a phone assistant: each new text arrives with a suggested reply "
       "in Sean's own words, plus the behaviour the classifiers predicted.")

engine = require_models()

SCENARIOS = [
    dict(sender="Jay · best friend", time="9:41 PM", Relationship="Best Friend", inv="Gaming", hype="High",
         imp="Low", size=5, cost=np.nan, when="Weekday", status="Busy", ctx="Pre-Exam",
         msg="val tonight? we're one short"),
    dict(sender="Nora · new friend", time="12:05 PM", Relationship="New Friend", inv="Dining", hype="Medium",
         imp="Low", size=4, cost=15.0, when="Weekday", status="Idle", ctx="Mid-day",
         msg="hey we're getting pho after class, wanna come?"),
    dict(sender="Girlfriend", time="6:30 PM", Relationship="Girlfriend", inv="Hangout", hype="High",
         imp="High", size=2, cost=30.0, when="Weekend", status="Idle", ctx="Night",
         msg="movie night saturday? I'll pick the movie"),
    dict(sender="Sam · friend", time="3:12 PM", Relationship="Friend", inv="Favor", hype="Medium",
         imp="Medium", size=2, cost=np.nan, when="Weekday", status="Busy", ctx="Class",
         msg="can u send me the notes from today's lecture"),
    dict(sender="Nora · new friend", time="4:20 PM", Relationship="New Friend", inv="Chatting", hype="High",
         imp="Medium", size=2, cost=np.nan, when="Weekday", status="Idle", ctx="Mid-day",
         msg="I got the internship!!"),
    dict(sender="Jay · best friend", time="8:02 PM", Relationship="Best Friend", inv="Favor", hype="Medium",
         imp="Low", size=2, cost=np.nan, when="Weekday", status="Idle", ctx="Night",
         msg="thanks for helping me move yesterday"),
]

if "custom_notifs" not in st.session_state:
    st.session_state["custom_notifs"] = []


def to_record(s):
    return {"Relationship": s["Relationship"], "Invitation Type": s["inv"], "Event Hype": s["hype"],
            "Importance": s["imp"], "Event Size": float(s["size"]), "Estimated Cost": s["cost"],
            "Time": s["when"], "Status": s["status"], "Context": s["ctx"], "Incoming Msg": s["msg"]}


def notif_html(s, resp, worded: str | None = None) -> str:
    p = resp.predictions
    routed = (f"Reaction: {resp.reaction.label}" if resp.is_statement else f"Decision: {p['decision']['label']}")
    labels = [f"Type: {resp.message_type.type}", routed, f"Style: {p['style']['label']}",
              f"Length: {p['length']['label']}", f"Continue: {p['continuation']['label']}"]
    chips = "".join(f'<span class="mini-chip">{esc(x)}</span>' for x in labels)
    score = resp.replies[0]["msg_sim"]
    retrieved = (f'<div class="muted" style="font-size:0.68rem">retrieved real reply: “{esc(resp.reply)}”</div>'
                 if worded else "")
    if resp.warning:
        chips += ('<div class="muted" style="font-size:0.68rem;margin-top:3px">Low confidence — no real '
                  'statement replies from Sean yet</div>')
    return f"""
    <div class="notif">
      <div class="notif-head"><span><span class="app-icon" style="background:#22C55E">✉</span>MESSAGES</span>
      <span>{esc(s['time'])}</span></div>
      <div class="notif-sender">{esc(s['sender'])}</div>
      <div>{esc(s['msg'])}</div>
      <div class="twin-suggest"><div class="lbl">Twin suggests · {score:.2f} match</div>
      “{esc(worded or resp.reply)}”{retrieved}<div>{chips}</div></div>
    </div>"""


EMAIL_NOTIF = """
<a href="email-twin" target="_self" style="text-decoration:none">
<div class="notif">
  <div class="notif-head"><span><span class="app-icon" style="background:#4F46E5">@</span>MAIL</span><span>9:12 AM</span></div>
  <div class="notif-sender">Dr. Dana Whitfield</div>
  <div>Quick meeting about your project proposal</div>
  <div class="twin-suggest"><div class="lbl">Email twin · prototype</div>
  Draft ready — needs Sean's approval. Tap to open →</div>
</div></a>"""

left, right = st.columns([1, 1.1], gap="large")
with left:
    items = SCENARIOS + st.session_state["custom_notifs"]
    use_genai = st.session_state.get("notif_genai", False) and bool(api_key())
    cache = st.session_state.setdefault("genai_cache", {})
    cards = []
    for s in items[::-1]:
        rec = to_record(s)
        resp = engine.respond(rec)
        worded = None
        if use_genai:
            k = hashlib.sha256(build_prompt(rec, resp, engine.df).encode("utf-8")).hexdigest()
            if k not in cache:
                cache[k] = generate(rec, resp, engine.df)
            worded = cache[k].reply or None
        cards.append(notif_html(s, resp, worded))
    cards = "".join(cards)
    st.markdown(f"""
    <div class="phone"><div class="screen">
      <div class="status-bar"><span>9:41</span><span>5G ▮▮▮ 82%</span></div>
      <div class="lock-time">9:41</div><div class="lock-date">Monday, November 30</div>
      {EMAIL_NOTIF}{cards}
    </div></div>""", unsafe_allow_html=True)

with right:
    st.toggle("GenAI wording (phrase each suggestion from the predictions)", key="notif_genai",
              disabled=not api_key(),
              help="Off by default: one API call per card. Needs OPENAI_API_KEY or ANTHROPIC_API_KEY in "
                   "Streamlit secrets.")
    st.markdown("#### Send the twin a new text")
    with st.form("notif"):
        sender = st.text_input("From", "Riley · friend")
        msg = st.text_input("Message", "wanna play badminton tmrw morning?",
                            help="Try a statement too, e.g. 'ugh I failed my midterm' or 'I'm outside'")
        c1, c2, c3 = st.columns(3)
        rel = c1.selectbox("Relationship", engine.df["Relationship"].value_counts().index.tolist(), index=0)
        inv = c2.selectbox("Invitation Type", engine.df["Invitation Type"].value_counts().index.tolist(), index=2)
        status = c3.selectbox("Sean is", ["Idle", "Busy", "Sick"])
        c1, c2 = st.columns(2)
        ctx = c1.selectbox("Context", engine.df["Context"].value_counts().index.tolist())
        when = c2.selectbox("Time", ["Weekday", "Weekend", "Longer Commitment"])
        if st.form_submit_button("Push notification", type="primary", icon=":material/notifications:"):
            st.session_state["custom_notifs"].append(dict(
                sender=sender, time="now", Relationship=rel, inv=inv, hype="Medium", imp="Medium", size=2,
                cost=np.nan, when=when, status=status, ctx=ctx, msg=msg))
            st.rerun()
    if st.session_state["custom_notifs"] and st.button("Clear my notifications"):
        st.session_state["custom_notifs"] = []
        st.rerun()

    st.markdown("#### What you're seeing")
    st.markdown(
        "- The **suggested reply** is Sean's best-matching real reply. Switch on *GenAI wording* to have the GenAI model "
        "phrase it instead, following the predicted Decision/Reaction, style, length and continuation (the real "
        "reply is then shown underneath).\n"
        "- **Statements get a Reaction, not Accept/Reject.** The Message Type step decides whether the text is an "
        "invite, request, question or a statement; statements get a Reaction (Hype, Sympathy, …). Sean has no real "
        "replies to statements in the data yet, so those suggestions are marked low confidence.\n"
        "- The chips are the Message Type plus the routed classifier outputs (Decision, Style, Length, whether he keeps the "
        "conversation going).\n"
        "- Nothing is sent automatically — the twin only *suggests*.")
    st.page_link("app_pages/7_email_twin.py", label="Open the Email twin prototype", icon=":material/mail:")
