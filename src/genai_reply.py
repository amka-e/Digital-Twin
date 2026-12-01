"""GenAI wording layer: Claude phrases Sean's reply, the analytical models decide what it says.

Division of labour (this is the point of the design):
  * Analytical AI (src/models.py, src/message_type.py, src/reaction.py) DECIDES the behaviour:
    Message Type, Decision or Reaction, Communication Style, Response Length, Conversation
    Continuation. It also retrieves Sean's real replies (src/twin.py).
  * GenAI (this module; Claude or OpenAI) only WORDS a reply that follows those decisions, answers what the
    sender actually said, and imitates Sean's real replies given as examples.
  * Afterwards the analytical side checks the wording against the decisions (length bucket,
    continuation, no invented details) — see check_reply().

Credentials: ANTHROPIC_API_KEY (Claude) or OPENAI_API_KEY (OpenAI; model via OPENAI_MODEL) from the
environment or Streamlit secrets; Claude is used when both are set. Without a key the app
still shows the full prompt (what the analytics hand to GenAI) and the retrieved reply.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import STYLE_MODEL_COL, is_unknown

MODEL = "claude-opus-5-5"
MAX_TOKENS = 4000  # thinking is always on for this model; the visible reply itself is short
OPENAI_DEFAULT_MODEL = "gpt-5.4-mini"  # override with the OPENAI_MODEL secret / env var

LENGTH_WORDS = {"Short": (1, 6), "Medium": (7, 14), "Long": (15, 25)}  # from Sean's data (p10-p90)
DECISION_MEANING = {
    "Accept": "Sean says YES — he agrees / will do it / will come.",
    "Reject": "Sean says NO — he declines (briefly, usually with a short reason).",
    "Delay": "Sean says NOT NOW — he can't right now but suggests later / another time.",
}
REACTION_MEANING = {
    "Hype": "be excited for them / congratulate them.",
    "Sympathy": "be supportive about the bad news or stress.",
    "Ask Follow-up": "ask them to tell more / what happened.",
    "Tease": "playfully tease back, keep it light.",
    "Agree/Opinion": "agree or give a quick opinion on what they said.",
    "Short Acknowledge": "acknowledge it briefly (ok / got it / np style).",
}
STYLE_MEANING = {
    "Direct": "direct and plain — no fluff, few words.",
    "Friendly": "warm and friendly.",
    "Playful/Other": "playful / joking.",
    "Formal": "polite and formal (full sentences, proper capitalisation) — this is how Sean writes to professors.",
}
FOLLOW_UP = re.compile(r"\?|\b(how about|what about|wanna|want to|let'?s|lets|we can|we could|maybe|when|wyd|"
                       r"how was|what happened|tell me)\b", re.I)


def _secret(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name)  # Streamlit Community Cloud: App settings -> Secrets
    except Exception:  # noqa: BLE001 - no secrets file / not running under Streamlit
        return None


def provider() -> str | None:
    """Which GenAI provider to use: Claude if an Anthropic key is set, else OpenAI if an OpenAI key is set."""
    if _secret("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _secret("OPENAI_API_KEY"):
        return "openai"
    return None


def api_key() -> str | None:
    p = provider()
    return _secret("ANTHROPIC_API_KEY" if p == "anthropic" else "OPENAI_API_KEY") if p else None


def model_name() -> str:
    return MODEL if provider() != "openai" else (_secret("OPENAI_MODEL") or OPENAI_DEFAULT_MODEL)


def style_profile(df: pd.DataFrame) -> str:
    """A short, data-derived description of how Sean texts (computed from his real replies)."""
    r = df["Actual Res Msg"].astype(str).str.strip()
    words = r.str.split().str.len()
    lower = (r.str[0].str.islower()).mean()
    period = r.str.endswith(".").mean()
    common = ["ofc", "sry", "kk", "alr", "tmr", "rn", "bro", "ye", "omw", "tn", "u", "ur", "im", "cant", "yea"]
    toks = r.str.lower().str.findall(r"[a-z']+").explode().value_counts()
    used = [w for w in common if toks.get(w, 0) >= 3]
    return (f"- Median reply is {int(np.median(words))} words; {np.mean(words <= 6):.0%} of replies are 6 words or "
            f"fewer.\n- {1 - lower:.0%} start with a capital letter; only {period:.0%} end with a period; he almost "
            f"never uses '!' or emojis.\n- Casual texting shorthand he really uses: {', '.join(used)}.\n"
            "- Typos and dropped apostrophes are normal for him (cant, im, u). He doesn't over-explain.\n"
            "- With professors he switches to polite, correct sentences.")


SYSTEM = """You write a single text-message reply in the voice of Sean, a university student, for a class \
demo of a "digital twin". An analytical model has ALREADY decided how Sean responds. Your only job is wording.

Rules:
1. Follow the analytical decisions exactly: the Decision or Reaction, the communication style, the length \
(word range) and whether he keeps the conversation going. Never change the decision.
2. Answer what the sender actually said or asked, so the reply clearly fits their message.
3. Sound like Sean: copy the tone, spelling habits and length of his real replies shown as examples. \
Do not copy an example word for word unless it genuinely fits.
4. Don't invent specific facts (times, places, names, grades) that aren't in the message or context. If he \
declines or delays, a short generic reason is fine; use the given context (e.g. pre-exam, in class, busy) \
when it is known.
5. Output only the reply text — no quotes, no explanation, no emojis unless his examples use them."""


@dataclass
class GenAIResult:
    reply: str = ""
    prompt: str = ""
    checks: list[dict] = field(default_factory=list)
    error: str = ""
    model: str = MODEL
    usage: dict = field(default_factory=dict)


def _known_context(record: dict) -> list[str]:
    keys = ["Relationship", "Invitation Type", "Event Hype", "Importance", "Event Size", "Estimated Cost", "Time",
            "Status", "Context"]
    return [f"{k}: {record.get(k)}" for k in keys if not is_unknown(record.get(k))]


def build_prompt(record: dict, resp, df: pd.DataFrame) -> str:
    """The user-turn prompt: the analytical decisions + context + Sean's real replies as examples."""
    p = resp.predictions
    length = p["length"]["label"]
    lo, hi = LENGTH_WORDS.get(length, (1, 8))
    if resp.is_statement:
        decision = (f"Message Type: {resp.message_type.type} (a statement, not an invite — Accept/Reject doesn't "
                    f"apply)\nReaction: {resp.reaction.label} — {REACTION_MEANING[resp.reaction.label]}")
    else:
        d = p["decision"]["label"]
        decision = f"Message Type: {resp.message_type.type}\nDecision: {d} — {DECISION_MEANING.get(d, d)}"
    cont = p["continuation"]["label"]
    cont_txt = ("YES — keep the conversation going (e.g. ask something back, suggest a time or next step)."
                if cont == "Yes" else "NO — close it off; don't ask anything back.")
    style = p["style"]["label"]
    ctx = _known_context(record)

    examples = [f'Sender: "{r["matched_incoming"]}"\nSean: "{r["reply"]}"' for r in resp.replies]
    extra = df[(df[STYLE_MODEL_COL] == style) & (df["Response Length"] == length)]
    if not resp.is_statement:  # examples must agree with the decision, or they pull the wording the wrong way
        extra = extra[extra["Decision"] == p["decision"]["label"]]
    extra = extra[~extra["Actual Res Msg"].isin([r["reply"] for r in resp.replies])].head(4)
    examples += [f'Sender: "{m}"\nSean: "{a}"' for m, a in zip(extra["Incoming Msg"], extra["Actual Res Msg"])]

    return (
        "ANALYTICAL DECISIONS (follow exactly)\n"
        f"{decision}\n"
        f"Communication style: {style} — {STYLE_MEANING.get(style, style)}\n"
        f"Response length: {length} — about {lo}-{hi} words.\n"
        f"Conversation continuation: {cont_txt}\n\n"
        "CONTEXT\n" + ("\n".join(ctx) if ctx else "Not given (only the message is known).") + "\n\n"
        "HOW SEAN TEXTS (measured from his 290 real replies)\n" + style_profile(df) + "\n\n"
        "SEAN'S REAL REPLIES TO SIMILAR MESSAGES (style examples)\n" + "\n\n".join(examples) + "\n\n"
        f'THE MESSAGE TO ANSWER\nSender: "{record["Incoming Msg"]}"\n\nWrite Sean\'s reply.'
    )


def check_reply(reply: str, resp, record: dict) -> list[dict]:
    """Analytical checks on the generated wording against the predictions."""
    p = resp.predictions
    words = len(reply.split())
    length = p["length"]["label"]
    lo, hi = LENGTH_WORDS.get(length, (1, 8))
    checks = [{"check": f"Length {length} ({lo}-{hi} words)", "ok": lo <= words <= hi + 2,
               "detail": f"{words} words"}]
    cont = p["continuation"]["label"]
    asks = bool(FOLLOW_UP.search(reply))
    checks.append({"check": f"Continuation {cont}", "ok": asks if cont == "Yes" else not reply.strip().endswith("?"),
                   "detail": "keeps it going" if asks else "closes it"})
    numbers = set(re.findall(r"\d+", reply)) - set(re.findall(r"\d+", record["Incoming Msg"]))
    checks.append({"check": "No invented numbers/times", "ok": not numbers,
                   "detail": ", ".join(sorted(numbers)) if numbers else "none added"})
    return checks


def _call_anthropic(prompt: str, client, out: GenAIResult) -> str | None:
    import anthropic

    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            output_config={"effort": "low"},  # short chat reply: low effort is enough
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError:
        out.error = "The Anthropic API key was rejected (authentication error)."
    except anthropic.RateLimitError:
        out.error = "Rate limited by the API — try again in a moment."
    except anthropic.APIStatusError as e:
        out.error = f"API error {e.status_code}: {e.message}"
    except anthropic.APIConnectionError:
        out.error = "Could not reach the API (network error)."
    else:
        if response.stop_reason == "refusal":
            out.error = "The model declined to write this reply."
            return None
        out.model = response.model
        out.usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return "".join(b.text for b in response.content if b.type == "text")
    return None


def _call_openai(prompt: str, client, out: GenAIResult, model: str) -> str | None:
    import openai

    kwargs = {}
    if model.startswith(("gpt-5", "gpt-6", "o")):  # reasoning models: keep thinking short for a chat reply
        kwargs["reasoning_effort"] = "low"
    try:
        response = client.chat.completions.create(
            model=model,
            max_completion_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            **kwargs,
        )
    except openai.AuthenticationError:
        out.error = "The OpenAI API key was rejected (authentication error)."
    except openai.RateLimitError:
        out.error = "Rate limited or out of credit on the OpenAI account — try again later."
    except openai.NotFoundError:
        out.error = f"OpenAI model '{model}' isn't available to this key — set OPENAI_MODEL to one that is."
    except openai.APIStatusError as e:
        out.error = f"API error {e.status_code}: {e.message}"
    except openai.APIConnectionError:
        out.error = "Could not reach the API (network error)."
    else:
        msg = response.choices[0].message
        if getattr(msg, "refusal", None):
            out.error = "The model declined to write this reply."
            return None
        out.model = response.model
        if response.usage:
            out.usage = {"input_tokens": response.usage.prompt_tokens,
                         "output_tokens": response.usage.completion_tokens}
        return msg.content or ""
    return None


def generate(record: dict, resp, df: pd.DataFrame, client=None, use_provider: str | None = None) -> GenAIResult:
    """Word Sean's reply with whichever provider has a key (Claude first, then OpenAI)."""
    prompt = build_prompt(record, resp, df)
    out = GenAIResult(prompt=prompt)
    prov = use_provider or provider()
    if prov is None:
        out.error = "No ANTHROPIC_API_KEY or OPENAI_API_KEY configured — showing the prompt only."
        return out
    model = MODEL if prov == "anthropic" else (_secret("OPENAI_MODEL") or OPENAI_DEFAULT_MODEL)
    out.model = model
    if client is None:
        if prov == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=_secret("ANTHROPIC_API_KEY"))
        else:
            import openai
            client = openai.OpenAI(api_key=_secret("OPENAI_API_KEY"))
    text = _call_anthropic(prompt, client, out) if prov == "anthropic" else _call_openai(prompt, client, out, model)
    if text is None:
        return out
    text = text.strip().strip('"').strip()
    if not text:
        out.error = "The model returned an empty reply — try Re-generate."
        return out
    out.reply = text
    out.checks = check_reply(text, resp, record)
    return out
