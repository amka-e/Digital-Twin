import numpy as np
import streamlit as st

from src.data import ORDINAL_LEVELS, TARGETS, UNKNOWN
import hashlib

from src.genai_reply import api_key, generate, model_name
from src.message_type import CONFIDENCE_THRESHOLD
from src.ui import chip, esc, get_metrics, header, prob_fig, require_models, tone_for

header("Page 5", "Predict & compare",
       "Type any message Sean might get — an invite, a question or just a statement. Only the message is "
       "required; add context if you know it.")

engine = require_models()
metrics = get_metrics()
df = engine.df

UNK = "Unknown / not needed"
CAT_FIELDS = {"f_rel": "Relationship", "f_inv": "Invitation Type", "f_time": "Time", "f_status": "Status",
              "f_ctx": "Context"}
EXAMPLES = [
    ("Invite", "yo valorant tonight? we need a 5th"),
    ("Invite", "wanna grab food after class?"),
    ("Question", "what time is the exam tmr?"),
    ("Statement", "I failed my midterm"),
    ("Statement", "bro guess what happened"),
    ("Statement", "that movie was mid"),
]


def reset_context():
    for k in list(CAT_FIELDS) + ["f_hype", "f_imp"]:
        st.session_state[k] = UNK
    st.session_state.pop("f_size", None)  # numbers reset to their blank (Unknown) default
    st.session_state.pop("f_cost", None)


def use_example(msg: str):
    reset_context()
    st.session_state["f_msg"] = msg
    st.session_state["run_example"] = True


if "f_msg" not in st.session_state:
    st.session_state["f_msg"] = ""
    reset_context()

st.markdown("**Quick try** <span class='muted'>(fills only the message — context stays Unknown)</span>",
            unsafe_allow_html=True)
cols = st.columns(len(EXAMPLES))
for col, (kind, msg) in zip(cols, EXAMPLES):
    col.button(f"{kind}: {msg}", key=f"ex_{msg}", on_click=use_example, args=(msg,), width="stretch")


def options(col):
    return [UNK] + df.loc[df[col] != UNKNOWN, col].value_counts().index.tolist()


with st.form("predict"):
    msg = st.text_area("Incoming message (required)", key="f_msg", height=80,
                       placeholder="e.g. 'bro guess what happened' or 'wanna play badminton tmr?'")
    with st.expander("Context — optional. Leave anything you don't know as “Unknown / not needed”.", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.selectbox("Relationship", options("Relationship"), key="f_rel")
        c2.selectbox("Invitation Type", options("Invitation Type"), key="f_inv")
        c3.selectbox("Event Hype", [UNK] + ORDINAL_LEVELS, key="f_hype")
        c4.selectbox("Importance", [UNK] + ORDINAL_LEVELS, key="f_imp")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.number_input("Event Size (people)", 1, 5000, value=None, key="f_size", placeholder="Unknown")
        c2.number_input("Estimated Cost ($, 0 = free)", 0.0, 5000.0, value=None, step=5.0, key="f_cost",
                        placeholder="Unknown")
        c3.selectbox("Time", options("Time"), key="f_time")
        c4.selectbox("Sean's Status", options("Status"), key="f_status")
        c5.selectbox("Context", options("Context"), key="f_ctx")
    submitted = st.form_submit_button("Ask the twin", type="primary", icon=":material/send:")


def current_record() -> dict:
    ss = st.session_state
    val = lambda k: None if ss.get(k) in (None, UNK) else ss[k]  # noqa: E731
    return {"Relationship": val("f_rel"), "Invitation Type": val("f_inv"), "Event Hype": val("f_hype"),
            "Importance": val("f_imp"), "Event Size": val("f_size"), "Estimated Cost": val("f_cost"),
            "Time": val("f_time"), "Status": val("f_status"), "Context": val("f_ctx"), "Incoming Msg": ss["f_msg"]}


# ---------------- rendering ----------------
def render_message_type(resp):
    mt = resp.message_type
    if mt.source == "classifier":
        conf = f"{mt.confidence:.0%} classifier confidence"
    else:
        conf = "rule-based"
    mode_tone = "teal" if resp.context_mode == "text + context" else "slate"
    st.markdown(
        f"**1 · Message Type** &nbsp;{chip(mt.type, 'amber' if resp.is_statement else 'teal')} "
        f"<span class='muted'>{conf} → routed to <b>{mt.routed_to}</b></span> &nbsp; "
        f"{chip('Predicted from: ' + resp.context_mode, mode_tone)}<br>"
        f"<span class='muted'>{esc(mt.why)} Rule: {esc(mt.rule)}"
        + (f" · cues: {esc(', '.join(mt.cues[:4]))}" if mt.cues else "") + "</span>",
        unsafe_allow_html=True)
    if mt.probs:
        probs = " · ".join(f"{k} {v:.0%}" for k, v in sorted(mt.probs.items(), key=lambda kv: -kv[1]))
        st.caption(f"Classifier probabilities ({len(mt.probs)} learnable types; threshold "
                   f"{CONFIDENCE_THRESHOLD:.0%}): {probs}")


def render_predictions(resp, actual: dict | None = None, prefix: str = "live"):
    st.markdown("**2 · Routed predictions**")
    cols = st.columns(4)
    for col, (key, p) in zip(cols, resp.predictions.items()):
        with col:
            if key == "decision" and resp.is_statement:
                r = resp.reaction
                st.markdown(f"**Decision**<br>{chip(resp.decision_label, 'slate')}<br><br>"
                            f"**Reaction**<br>{chip(r.label, 'amber')}", unsafe_allow_html=True)
                if r.source == "rules":
                    st.caption(f"Rule-based — there aren't enough real statement replies to train a Reaction "
                               f"model yet. Rule: {r.rule}" + (f" (cues: {', '.join(r.cues[:3])})" if r.cues else ""))
                else:
                    st.caption(f"Reaction classifier, {r.confidence:.0%} confident.")
                continue
            label = p["label"]
            line = f"**{p['target']}**<br>{chip(label, tone_for(label))}"
            if actual is not None:
                ok = actual[key] == label
                line += f"<br><span class='muted'>Sean: <b>{esc(actual[key])}</b> {'✅' if ok else '❌'}</span>"
            st.markdown(line, unsafe_allow_html=True)
            st.plotly_chart(prob_fig(p["probs"]), width="stretch", key=f"p_{prefix}_{key}")
    if any(p["kind"] != "probability" for p in resp.predictions.values()):
        st.caption("Bars for Linear SVM are relative confidence (softmax of decision scores), not calibrated "
                   "probabilities.")


def render_replies(message, resp, actual_reply: str | None = None):
    st.markdown("**3 · Twin's reply** <span class='muted'>(retrieved from Sean's real replies — never "
                "generated)</span>", unsafe_allow_html=True)
    if resp.warning:
        st.warning(resp.warning, icon=":material/info:")
    left, right = st.columns(2)
    with left:
        st.markdown(f'<div class="bubble-in">{esc(message)}</div>', unsafe_allow_html=True)
        top = resp.replies[0]
        st.markdown(f'<div class="bubble-out" style="margin-top:0.6rem">{esc(top["reply"])}</div>',
                    unsafe_allow_html=True)
        st.markdown(f"<span class='muted'>score {top['score']:.2f} · " + " · ".join(map(esc, top["why"])) +
                    f"<br>Originally Sean's reply to “{esc(top['matched_incoming'])}” "
                    f"({esc(top['relationship'])}, {esc(top['message_type'])})</span>", unsafe_allow_html=True)
        if actual_reply is not None:
            st.markdown("<br>**What Sean actually said**", unsafe_allow_html=True)
            st.markdown(f'<div class="bubble-real">{esc(actual_reply)}</div>', unsafe_allow_html=True)
    with right:
        st.markdown("**Alternatives**")
        for r in resp.replies[1:]:
            st.markdown(f'<div class="alt-reply">“{esc(r["reply"])}”<br><span class="muted">score {r["score"]:.2f} · '
                        + " · ".join(map(esc, r["why"])) + f'<br>to “{esc(r["matched_incoming"])}”</span></div>',
                        unsafe_allow_html=True)
        for n in resp.notes:
            st.caption(n)


def render_genai(record, resp, actual_reply: str | None = None, prefix: str = "live"):
    st.markdown("**4 · GenAI-worded reply** <span class='muted'>(the GenAI model writes the words; the analytical models "
                "above decided what it must say)</span>", unsafe_allow_html=True)
    cache = st.session_state.setdefault("genai_cache", {})
    has_key = bool(api_key())
    from src.genai_reply import build_prompt
    prompt = build_prompt(record, resp, engine.df)
    k = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if not has_key:
        st.info("GenAI wording is off: add `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to Streamlit secrets (or the "
                "environment) to enable "
                "it. The prompt below shows exactly what the analytical models would hand to it.",
                icon=":material/key:")
    elif k not in cache:
        auto = st.session_state.get("genai_auto", True)
        if auto or st.button("Generate wording", key=f"gen_{prefix}", icon=":material/edit_note:"):
            with st.spinner(f"{model_name()} is wording the reply…"):
                cache[k] = generate(record, resp, engine.df)
    res = cache.get(k)
    if res is not None and res.error:
        st.warning(res.error)
    elif res is not None:
        cols = st.columns(2 if actual_reply is not None else 1)
        with cols[0]:
            st.markdown(f'<div class="bubble-out" style="background:#7C3AED">{esc(res.reply)}</div>',
                        unsafe_allow_html=True)
            checks = " ".join(chip(("✓ " if c["ok"] else "⚠ ") + f"{c['check']}: {c['detail']}",
                                   "teal" if c["ok"] else "amber") for c in res.checks)
            st.markdown(f"<span class='muted'>Analytical checks on the wording:</span><br>{checks}",
                        unsafe_allow_html=True)
            st.caption(f"{res.model} · {res.usage.get('input_tokens', 0)} input / "
                       f"{res.usage.get('output_tokens', 0)} output tokens")
        if actual_reply is not None:
            with cols[1]:
                st.markdown(f'<div class="bubble-real">{esc(actual_reply)}</div>', unsafe_allow_html=True)
                st.caption("What Sean actually said")
        if st.button("Re-generate", key=f"regen_{prefix}", icon=":material/refresh:"):
            cache.pop(k, None)
            st.rerun()
    with st.expander("What the analytical AI sent to GenAI (the full prompt)"):
        st.code(prompt, language="text", wrap_lines=True)


if api_key():
    st.toggle("Auto-generate GenAI wording", value=True, key="genai_auto",
              help="Each new prediction calls Claude once (results are cached per prompt).")

run = submitted or st.session_state.pop("run_example", False)
if run:
    st.session_state["last_record"] = current_record()
if "last_record" in st.session_state:
    record = st.session_state["last_record"]
    if not str(record["Incoming Msg"]).strip():
        st.warning("Type an incoming message first.")
    else:
        resp = engine.respond(record)
        st.divider()
        render_message_type(resp)
        st.write("")
        render_predictions(resp)
        st.write("")
        render_replies(record["Incoming Msg"], resp)
        st.write("")
        render_genai(record, resp)

# ---------------- held-out test ----------------
st.divider()
st.subheader("Test on a held-out row")
st.caption("Picks a random row from the test split — the classifiers never saw it, and its own reply is removed "
           "from the retrieval pool — then compares the twin with what Sean really did (full context given).")
test_ids = metrics["meta"]["test_ids"]
if st.button("Draw a held-out message", icon=":material/casino:"):
    rng = np.random.default_rng(42 + st.session_state.get("draws", 0))
    st.session_state["draws"] = st.session_state.get("draws", 0) + 1
    st.session_state["heldout_id"] = int(rng.choice(test_ids))

if "heldout_id" in st.session_state and (df["Id"] == st.session_state["heldout_id"]).any():
    row = df[df["Id"] == st.session_state["heldout_id"]].iloc[0]
    record = engine.record_from_row(row)
    resp = engine.respond(record, exclude_ids=(int(row["Id"]),))
    ctx_chips = " ".join(chip(f"{k}: {row[k]}", "slate") for k in
                         ["Relationship", "Invitation Type", "Event Hype", "Importance", "Time", "Status", "Context"])
    st.markdown(f"Row **#{row['Id']}** &nbsp; {ctx_chips}", unsafe_allow_html=True)
    render_message_type(resp)
    actual = {k: str(row[spec["column"]]) for k, spec in TARGETS.items()}
    render_predictions(resp, actual=actual, prefix="heldout")
    render_replies(row["Incoming Msg"], resp, actual_reply=row["Actual Res Msg"])
    st.write("")
    render_genai(record, resp, actual_reply=row["Actual Res Msg"], prefix="heldout")
    hits = sum(actual[k] == p["label"] for k, p in resp.predictions.items())
    st.caption(f"{hits}/4 behaviour labels match Sean on this message.")
