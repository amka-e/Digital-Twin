"""Reaction: what kind of response a statement calls for (statements/banter/greetings only).

Six reactions: Hype, Sympathy, Ask Follow-up, Tease, Agree/Opinion, Short Acknowledge.

The dataset has no real statement replies yet, so Reaction is decided by transparent rules.
A trained Reaction model is only used once real labeled statement rows exist with at least
REACTION_MIN_ROWS rows in at least two classes (see data/statements_template.csv); even then
the rules take over when the model is unsure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .message_type import BANTER, EMOTIONAL, GREETING

REACTIONS = ["Hype", "Sympathy", "Ask Follow-up", "Tease", "Agree/Opinion", "Short Acknowledge"]
REACTION_MIN_ROWS = 30
CONFIDENCE_THRESHOLD = 0.6

SAD = [r"\bfailed\b", r"\bsick\b", r"\btired\b", r"\bexhausted\b", r"\bstress", r"\bsad\b", r"\bugh+\b",
       r"\bbad day\b", r"\bworst\b", r"\bhate\b", r"\bcry", r"\bupset\b", r"\bbroke (?:up|down)\b", r"\blost\b",
       r"\bscared\b", r"\bnervous\b", r"\blonely\b", r"\bhurt", r"\bfml\b", r"\bso done\b",
       r"😭", r"😢", r"😞", r"🥺", r"\bdied\b", r"\bfired\b", r"\brejected\b", r"\bcan'?t sleep\b"]
HYPE = [r"\bgot (?:the|an?|into|accepted|in)\b", r"\bpassed\b", r"\bwon\b", r"\baced\b", r"\baccepted\b",
        r"\bpromot", r"\bhired\b", r"\bfinally\b", r"\blet'?s go+\b", r"\bomg+\b", r"\bexcited\b", r"\bcan'?t wait\b",
        r"\bso happy\b", r"🥳", r"🎉", r"\bi did it\b", r"\bnailed\b", r"!!+"]
FOLLOW_UP = [r"\bguess what\b", r"\bhappened\b", r"\byou won'?t believe\b", r"\bu won'?t believe\b",
             r"\bdid (?:you|u) (?:see|hear)\b", r"\bi have to tell (?:you|u)\b", r"\bstory\b", r"\bnews\b",
             r"\bhow (?:are|r) (?:you|u)\b", r"\bhow was\b", r"\bwyd\b", r"\bwhat'?s up\b", r"\bwassup\b",
             r"\bhow'?s it going\b"]
OPINION = [r"\bmid\b", r"\bfire\b", r"\btrash\b", r"\boverrated\b", r"\bunderrated\b", r"\bgoated\b",
           r"\b(?:was|is|so) (?:good|bad|crazy|insane|boring|fun|hard|easy)\b", r"\bi think\b", r"\bngl\b",
           r"\blowkey\b", r"\bhighkey\b", r"\bhonestly\b", r"\bbest\b", r"\bslaps\b"]
ACK = [r"\bthank", r"\bthx\b", r"\bty\b", r"\bsorry\b", r"\bsry\b", r"\bi'?m (?:outside|here|home)\b", r"\bomw\b",
       r"\bmoved\b", r"\bcancel+ed\b", r"\bfyi\b", r"\bgood ?night\b", r"\bgn\b", r"\bbye\b", r"\bttyl\b"]


def _hits(patterns, text):
    return [m.group(0) for p in patterns for m in [re.search(p, text, re.I)] if m]


@dataclass
class ReactionResult:
    label: str
    source: str               # "rules" or "classifier"
    cues: list[str] = field(default_factory=list)
    rule: str = ""
    confidence: float | None = None
    probs: dict = field(default_factory=dict)


def rule_reaction(message: str, message_type: str) -> ReactionResult:
    text = str(message)
    if message_type == BANTER:
        return ReactionResult("Tease", "rules", _hits([r"\blo+l\b", r"\blma+o+\b", r"\bbruh\b", r"💀", r"😂"], text),
                              "Banter → tease back")
    sad = _hits(SAD, text)
    if sad:
        return ReactionResult("Sympathy", "rules", sad, "Sad / stressful words → sympathy")
    ack = _hits(ACK, text)
    if ack and message_type != EMOTIONAL:
        return ReactionResult("Short Acknowledge", "rules", ack, "Thanks, apology, update or sign-off → short reply")
    hype = _hits(HYPE, text)
    if hype:
        return ReactionResult("Hype", "rules", hype, "Exciting news → hype")
    follow = _hits(FOLLOW_UP, text)
    if follow:
        return ReactionResult("Ask Follow-up", "rules", follow, "Unfinished story or check-in → ask a follow-up")
    opinion = _hits(OPINION, text)
    if opinion:
        return ReactionResult("Agree/Opinion", "rules", opinion, "Opinion words → agree or give an opinion")
    if ack:
        return ReactionResult("Short Acknowledge", "rules", ack, "Thanks or apology → short reply")
    if message_type == GREETING:
        return ReactionResult("Short Acknowledge", "rules", [], "Greeting → greet back")
    return ReactionResult("Short Acknowledge", "rules", [], "No strong cue → short acknowledgement")


def predict_reaction(message: str, message_type: str, model=None) -> ReactionResult:
    rule = rule_reaction(message, message_type)
    if model is None:
        return rule
    from .models import predict_proba_safe  # local import avoids a cycle
    probs, classes, _ = predict_proba_safe(model, pd.DataFrame({"Incoming Msg": [message]}))
    p = dict(zip([str(c) for c in classes], map(float, probs[0])))
    best = max(p, key=p.get)
    if p[best] < CONFIDENCE_THRESHOLD:
        rule.probs = p
        rule.rule += f" (classifier unsure: {best} {p[best]:.0%})"
        return rule
    return ReactionResult(best, "classifier", rule.cues, "Trained Reaction classifier", p[best], p)
