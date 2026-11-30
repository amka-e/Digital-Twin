import numpy as np
import streamlit as st

from src.data import ORDINAL_LEVELS, TARGETS
from src.twin import SOURCE_LABELS
from src.ui import chip, esc, get_metrics, header, prob_fig, require_models, tone_for

header("Page 5", "Predict & compare",
       "Describe a message Sean receives — an invite, a question or just a statement. Rules detect the intent, "
       "classifiers predict how he'd respond, and retrieval finds the reply.")

engine = require_models()
metrics = get_metrics()
df = engine.df

EXAMPLES = {
    "— pick an example —": None,
    "Best friend, gaming night before an exam": dict(Relationship="Best Friend", **{"Invitation Type": "Gaming"},
        hype="High", imp="Low", size=5, cost=0.0, time="Weekday", status="Busy", ctx="Pre-Exam",
        msg="yo valorant tonight? we need a 5th"),
    "New friend, lunch after class": dict(Relationship="New Friend", **{"Invitation Type": "Dining"},
        hype="Medium", imp="Low", size=4, cost=15.0, time="Weekday", status="Idle", ctx="Mid-day",
        msg="Wanna grab food after class?"),
    "Professor, meeting request": dict(Relationship="Professor", **{"Invitation Type": "Meeting"},
        hype="Medium", imp="Critically High", size=2, cost=0.0, time="Weekday", status="Idle", ctx="Class",
        msg="Could you come by my office tomorrow to discuss your project?"),
    "Girlfriend, weekend plans": dict(Relationship="Girlfriend", **{"Invitation Type": "Hangout"},
        hype="High", imp="High", size=2, cost=40.0, time="Weekend", status="Idle", ctx="Night",
        msg="Can we go out this weekend? I miss you"),
    "Friend asking a favor while busy": dict(Relationship="Friend", **{"Invitation Type": "Favor"},
        hype="Medium", imp="Medium", size=2, cost=0.0, time="Weekday", status="Busy", ctx="Project",
        msg="Can you help me move some boxes later today?"),
    "Statement: friend shares good news": dict(Relationship="Friend", **{"Invitation Type": "Chatting"},
        hype="High", imp="Medium", size=2, cost=0.0, time="Weekday", status="Idle", ctx="Mid-day",
        msg="I got the internship!!"),
    "Statement: best friend venting": dict(Relationship="Best Friend", **{"Invitation Type": "Chatting"},
        hype="Low", imp="Medium", size=2, cost=0.0, time="Weekday", status="Busy", ctx="Night",
        msg="ugh I failed my stats midterm"),
    "Statement: friend says thanks": dict(Relationship="Friend", **{"Invitation Type": "Favor"},
        hype="Medium", imp="Low", size=2, cost=0.0, time="Weekday", status="Idle", ctx="Mid-day",
        msg="thanks for helping me move yesterday"),
    "Statement: professor update": dict(Relationship="Professor", **{"Invitation Type": "Meeting"},
        hype="Medium", imp="High", size=2, cost=0.0, time="Weekday", status="Idle", ctx="Class",
        msg="The meeting has been moved to 3pm tomorrow"),
    "Check-in: girlfriend asks about your day": dict(Relationship="Girlfriend", **{"Invitation Type": "Chatting"},
        hype="Medium", imp="Medium", size=2, cost=0.0, time="Weekday", status="Idle", ctx="Night",
        msg="how was your day?"),
}

def apply_example():
    ex = EXAMPLES[st.session_state["example"]]
    if ex is None:
        return
    st.session_state.update({
        "f_rel": ex["Relationship"], "f_inv": ex["Invitation Type"], "f_hype": ex["hype"], "f_imp": ex["imp"],
        "f_size": ex["size"], "f_cost": ex["cost"], "f_time": ex["time"], "f_status": ex["status"],
        "f_ctx": ex["ctx"], "f_msg": ex["msg"],
    })


def options(col):
    return df[col].value_counts().index.tolist()


DEFAULTS = {"f_rel": "Best Friend", "f_inv": "Gaming", "f_hype": "High", "f_imp": "Low", "f_size": 5,
            "f_cost": 0.0, "f_time": "Weekday", "f_status": "Busy", "f_ctx": "Pre-Exam",
            "f_msg": "yo valorant tonight? we need a 5th"}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.selectbox("Quick-fill", list(EXAMPLES), key="example", on_change=apply_example)

with st.form("predict"):
    c1, c2, c3, c4 = st.columns(4)
    rel = c1.selectbox("Relationship", options("Relationship"), key="f_rel")
    inv = c2.selectbox("Invitation Type", options("Invitation Type"), key="f_inv")
    hype = c3.selectbox("Event Hype", ORDINAL_LEVELS, key="f_hype")
    imp = c4.selectbox("Importance", ORDINAL_LEVELS, key="f_imp")
    c1, c2, c3, c4, c5 = st.columns(5)
    size = c1.number_input("Event Size (people)", 1, 5000, key="f_size")
    cost = c2.number_input("Estimated Cost ($, 0 = none)", 0.0, 5000.0, step=5.0, key="f_cost")
    time_ = c3.selectbox("Time", options("Time"), key="f_time")
    status = c4.selectbox("Sean's Status", options("Status"), key="f_status")
    ctx = c5.selectbox("Context", options("Context"), key="f_ctx")
    msg = st.text_area("Incoming message", key="f_msg", height=80)
    submitted = st.form_submit_button("Ask the twin", type="primary", icon=":material/send:")


def render_intent(resp):
    it = resp.intent
    tone = "teal" if it.intent == "invitation" else "amber"
    cues = ", ".join(f"“{c}”" for c in it.cues[:4]) or "none"
    st.markdown(f"**Message intent** &nbsp;{chip(it.label, tone)} {chip(it.subtype_label, 'slate')}"
                f"<br><span class='muted'>Rule: {esc(it.rule)} · cues: {esc(cues)}</span>", unsafe_allow_html=True)


def render_predictions(resp, actual: dict | None = None, prefix: str = "live"):
    preds = resp.predictions
    render_intent(resp)
    cols = st.columns(4)
    for col, (key, p) in zip(cols, preds.items()):
        with col:
            if key == "decision" and resp.is_statement:
                st.markdown(f"**{p['target']}**<br>{chip(resp.decision_label, 'amber')}", unsafe_allow_html=True)
                st.caption("Accept / Reject / Delay only applies to invitations. For a statement the twin "
                           "reacts instead, using the statement reply bank.")
                continue
            label = p["label"]
            line = f"**{p['target']}**<br>{chip(label, tone_for(label))}"
            if actual is not None:
                ok = actual[key] == label
                line += f"<br><span class='muted'>Sean: <b>{esc(actual[key])}</b> {'✅' if ok else '❌'}</span>"
            st.markdown(line, unsafe_allow_html=True)
            st.plotly_chart(prob_fig(p["probs"]), width="stretch", key=f"p_{prefix}_{key}")
    kinds = {p["kind"] for p in preds.values()}
    if any(k != "probability" for k in kinds):
        st.caption("Bars for Linear SVM are relative confidence (softmax of decision scores), not calibrated probabilities.")


def reply_meta(r) -> str:
    if r["kind"] == "statement":
        src = SOURCE_LABELS.get(r["source"], r["source"])
        return (f"bank match {r['msg_sim']:.2f} to “{esc(r['matched_incoming'])}” · {esc(r['relationship'])} · "
                f"<b>{esc(src)}</b>")
    spec = "reusable" if r["specificity"] == 0 else f"specific details {r['specificity']:.0%}"
    return (f"score {r['score']:.2f} · message similarity {r['msg_sim']:.2f} · context match "
            f"{r['context_match']:.0%} · {spec} · originally to “{esc(r['matched_incoming'])}” "
            f"({esc(r['relationship'])})")


def render_replies(message, resp, actual_reply: str | None = None):
    left, right = st.columns(2)
    with left:
        st.markdown("**Incoming**")
        st.markdown(f'<div class="bubble-in">{esc(message)}</div>', unsafe_allow_html=True)
        st.markdown("<br>**Twin's reply** <span class='muted'>(retrieved, not generated)</span>", unsafe_allow_html=True)
        top = resp.replies[0]
        st.markdown(f'<div class="bubble-out">{esc(top["reply"])}</div>', unsafe_allow_html=True)
        st.markdown(f"<span class='muted'>{reply_meta(top)}</span>", unsafe_allow_html=True)
        if actual_reply is not None:
            st.markdown("<br>**What Sean actually said**", unsafe_allow_html=True)
            st.markdown(f'<div class="bubble-real">{esc(actual_reply)}</div>', unsafe_allow_html=True)
    with right:
        st.markdown("**Alternatives**")
        for r in resp.replies[1:]:
            st.markdown(f'<div class="alt-reply">“{esc(r["reply"])}”<br><span class="muted">{reply_meta(r)}'
                        f'</span></div>', unsafe_allow_html=True)
        for n in resp.notes:
            st.caption(n)


if submitted or "last_record" in st.session_state:
    record = {"Relationship": rel, "Invitation Type": inv, "Event Hype": hype, "Importance": imp,
              "Event Size": float(size), "Estimated Cost": float(cost) if cost > 0 else np.nan,
              "Time": time_, "Status": status, "Context": ctx, "Incoming Msg": msg}
    if submitted:
        st.session_state["last_record"] = record
    record = st.session_state["last_record"]
    if not record["Incoming Msg"].strip():
        st.warning("Type an incoming message first.")
    else:
        resp = engine.respond(record)
        st.divider()
        render_predictions(resp)
        render_replies(record["Incoming Msg"], resp)

# ---------------- held-out test ----------------
st.divider()
st.subheader("Test on a held-out row")
st.caption("Picks a random row from the test split — the classifiers never saw it, and its own reply is removed "
           "from the retrieval pool — then compares the twin with what Sean really did.")
test_ids = metrics["meta"]["test_ids"]
if st.button("Draw a held-out message", icon=":material/casino:"):
    rng = np.random.default_rng(42 + st.session_state.get("draws", 0))
    st.session_state["draws"] = st.session_state.get("draws", 0) + 1
    st.session_state["heldout_id"] = int(rng.choice(test_ids))

if "heldout_id" in st.session_state:
    row = df[df["Id"] == st.session_state["heldout_id"]].iloc[0]
    record = engine.record_from_row(row)
    resp = engine.respond(record, exclude_ids=(int(row["Id"]),))
    ctx_chips = " ".join(chip(f"{k}: {row[k]}", "slate") for k in
                         ["Relationship", "Invitation Type", "Event Hype", "Importance", "Time", "Status", "Context"])
    st.markdown(f"Row **#{row['Id']}** &nbsp; {ctx_chips}", unsafe_allow_html=True)
    actual = {k: str(row[spec["column"]]) for k, spec in TARGETS.items()}
    render_predictions(resp, actual=actual, prefix="heldout")
    render_replies(row["Incoming Msg"], resp, actual_reply=row["Actual Res Msg"])
    hits = sum(actual[k] == p["label"] for k, p in resp.predictions.items())
    st.caption(f"{hits}/4 behaviour labels match Sean on this message.")
