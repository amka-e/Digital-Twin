"""Message Type: the first step of the twin. Rule-based labeler + trained classifier.

Seven types. The first three are routed to the Decision model (Accept/Reject/Delay);
the other four are routed to the Reaction target (Hype, Sympathy, ...).

The rule labeler is transparent (every label lists the cue that fired). It is used
  * to label the 290 dataset rows (hand-correctable via data/message_types_for_review.csv),
  * as the fallback when the classifier is unsure or the type is one the classifier
    has too few examples of.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT

INVITATION, REQUEST, QUESTION = "Invitation", "Request/Favor", "Question"
NEWS, EMOTIONAL, BANTER, GREETING = "Statement-News", "Statement-Emotional", "Banter/Joke", "Greeting/Check-in"
MESSAGE_TYPES = [INVITATION, REQUEST, QUESTION, NEWS, EMOTIONAL, BANTER, GREETING]
DECISION_TYPES = {INVITATION, REQUEST, QUESTION}      # -> Decision model
REACTION_TYPES = {NEWS, EMOTIONAL, BANTER, GREETING}  # -> Reaction target

REVIEW_PATH = ROOT / "data" / "message_types_for_review.csv"
CONFIDENCE_THRESHOLD = 0.6
MIN_TYPE_EXAMPLES = 8  # a type needs this many labeled rows before the classifier may predict it


def _any(patterns, text):
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m.group(0).strip()
    return None


def _all(patterns, text):
    return [m.group(0).strip() for p in patterns for m in [re.search(p, text, re.I)] if m]


CHECK_IN = [r"\bhow (?:are|r) (?:you|u)\b", r"\bhow'?s it going\b", r"\bhow was (?:your|ur)\b", r"\bwyd\b",
            r"\bwhat(?:'re| are| r) (?:you|u) (?:doing|up to)\b", r"\bwhat'?s up\b", r"\bwassup\b", r"^sup\b",
            r"\b(?:you|u) good\b", r"\bhow'?s (?:your|ur) (?:day|week|weekend)\b", r"\bhow (?:have|you) been\b"]
GREETING_ONLY = [r"^(?:hey+|hi+|hello+|yo+|heyy+|hii+|good morning|morning|gm|good night|gn|night)\b[\s!.~]*$",
                 r"^(?:hey+|hi+|hello+|yo+)\s+\w+[\s!.~]*$", r"^(?:ttyl|bye+|see (?:you|u|ya)(?: tmr| later)?)[\s!.]*$"]
STRONG_REQUEST = [r"\bhelp\b", r"\bfavou?r\b", r"\bbring\b", r"\bsend (?:me|it|us)\b", r"\blend\b", r"\bborrow\b",
                  r"\bpick (?:me|us) up\b", r"\bfix\b", r"\bprint\b", r"\bcomment\b", r"\bcheck (?:my|this|it)\b",
                  r"\bcan i (?:ask|call|talk|stay|sleep|crash|get|use)\b", r"\bcall (?:me|u|you)\b",
                  r"\bwalk (?:me|us)\b", r"\bcover for me\b", r"\bremind me\b"]
WEAK_REQUEST = [r"\b(?:can|could|would|will) (?:you|u) \w+", r"\bplease\b", r"\bpls\b", r"\bplz\b"]
INVITE_CUES = [r"\bwann?a\b", r"\bwant to\b", r"\bdown (?:to|for)\b", r"\bcome\b", r"\bcoming\b", r"\bjoin\b",
               r"\blet'?s\b", r"\b(?:are|r|ru) (?:you|u)? ?(?:free|available|down|around|awake)\b", r"\bfree\?",
               r"\b(?:you|u) down\b", r"\bget on+\b", r"\bhop on\b", r"\b(?:we|you|u) (?:should|shd)\b",
               r"\bshould we\b", r"\bcan we\b", r"\bhow about\b", r"\bare (?:we|yall|y'all)\b", r"\bbooked\b",
               r"\bmeet\b", r"\bplay(?:ing)?\b", r"\bgoing\b", r"\bgo (?:today|tonight|tmr|now)\b",
               r"\bwe (?:can|could)\b", r"\bplan\b", r"\btalk to me\b", r"\blmk if\b", r"\blet me know if\b",
               r"\btogether\b", r"\bi got (?:you|u)\b", r"\btreat (?:you|u)\b", r"\bthoughts\?",
               r"\bwould (?:you|u) like\b", r"\bup for\b", r"\bcal+\b(?! (?:you|u) later)",
               r"\bneed (?:a (?:fifth|5th)|one more)\b", r"\bhow does that sound\b"]
EVENT_WORDS = ["val", "valorant", "siege", "uno", "rank up", "ranked", "badminton", "gym", "workout", "party", "show",
               "event", "drop-in", "drop-ins", "drop in", "free play", "court", "dinner", "lunch", "food", "eat", "ktv",
               "club", "shopping", "ramen", "movie", "smoke", "drinks", "study", "library", "mall", "bbq", "keg",
               "hot pot", "hotpot", "noodle", "coffee", "boba"]
QUESTION_START = re.compile(r"^(?:do|does|did|is|are|r|was|were|will|have|has|what|when|where|who|why|which|how)\b",
                            re.I)
BANTER_CUES = [r"\blo+l\b", r"\blma+o+\b", r"\blmfao\b", r"\bha(?:ha)+\b", r"\bbruh\b", r"\bjk\b", r"💀", r"😂",
               r"🤣", r"\bdead\b", r"\bur (?:so )?(?:bad|trash|washed)\b", r"\bskill issue\b"]
EMOTION_CUES = [r"\bfailed\b", r"\bsick\b", r"\btired\b", r"\bexhausted\b", r"\bstress", r"\bsad\b", r"\bugh+\b",
                r"\bbad day\b", r"\bworst\b", r"\bhate\b", r"\bcry", r"\bupset\b", r"\bangry\b", r"\bmad\b",
                r"\bmiss (?:you|u)\b", r"\blove (?:you|u)\b", r"\bso happy\b", r"\bexcited\b", r"\bcan'?t wait\b",
                r"\bomg+\b", r"\blet'?s go+\b", r"\bthank", r"\bthx\b", r"\bsorry\b", r"\bsry\b", r"\bcongrat",
                r"\bhappy (?:birthday|bday)\b", r"\bproud\b", r"\bscared\b", r"\bnervous\b", r"\blonely\b",
                r"😭", r"😢", r"😡", r"🥳", r"😍", r"❤", r"🥺", r"!!+"]
NEWS_CUES = [r"\bguess what\b", r"\bhappened\b", r"\bjust (?:got|found|saw|heard|finished|landed|arrived)\b",
             r"\bi got\b", r"\bfinally\b", r"\bpassed\b", r"\bwon\b", r"\bheard\b", r"\bdid (?:you|u) (?:see|hear)\b",
             r"\b(?:was|is|so) (?:mid|fire|trash|good|bad|crazy|insane|overrated|goated)\b", r"\bmid\b",
             r"\bi'?m (?:outside|here|home|on my way|at)\b", r"\bomw\b", r"\bcancel+ed\b", r"\bmoved\b", r"\bfyi\b"]


@dataclass
class RuleLabel:
    type: str
    cues: list[str] = field(default_factory=list)
    rule: str = ""


def rule_label(message: str) -> RuleLabel:
    text = " ".join(str(message).strip().split())
    low = text.lower()
    has_q = "?" in text
    events = [w for w in EVENT_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]

    greet = _any(GREETING_ONLY, low)
    if greet:
        return RuleLabel(GREETING, [greet], "Greeting / sign-off only")
    strong = _all(STRONG_REQUEST, low)
    invite = _all(INVITE_CUES, low)
    weak = _all(WEAK_REQUEST, low)
    check = _any(CHECK_IN, low)
    if check and not (strong or invite):
        return RuleLabel(GREETING, [check], "Asks how Sean is / what he's up to")
    if strong:
        return RuleLabel(REQUEST, strong, "Asks Sean for help or a favour")
    if invite:
        return RuleLabel(INVITATION, invite + events, "Invite phrase found")
    if weak:
        return RuleLabel(REQUEST, weak, "Asks Sean to do something")

    words = len(text.split())
    if has_q and (events or (words <= 4 and not QUESTION_START.search(text))):
        return RuleLabel(INVITATION, events + ["?"], "Short question about an activity (e.g. 'Smoke?', 'Playing tmr?')")
    if has_q or QUESTION_START.search(text):
        return RuleLabel(QUESTION, ["?"] if has_q else [QUESTION_START.search(text).group(0)],
                         "Asks for information, no invite or request")

    banter = _all(BANTER_CUES, low)
    emotion = _all(EMOTION_CUES, text)
    news = _all(NEWS_CUES, low)
    if banter and not emotion:
        return RuleLabel(BANTER, banter, "Joke / banter cue")
    if emotion:
        return RuleLabel(EMOTIONAL, emotion, "Emotion cue (venting or excited)")
    if news:
        return RuleLabel(NEWS, news, "News, update or opinion cue")
    if events or words <= 2:
        return RuleLabel(INVITATION, events or [text], "Short activity ping (like 'Val' or 'Yorkdale')")
    return RuleLabel(NEWS, [], "No question, request or invite — a plain statement")


# ---------------- labels for the dataset (rules + optional hand corrections) ----------------
def label_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return Id, Incoming Msg, Rule Type, Rule Cues, Corrected Type, Message Type."""
    rules = [rule_label(m) for m in df["Incoming Msg"]]
    out = pd.DataFrame({
        "Id": df["Id"].to_numpy(), "Incoming Msg": df["Incoming Msg"].to_numpy(),
        "Invitation Type": df["Invitation Type"].to_numpy(),
        "Rule Type": [r.type for r in rules], "Rule Cues": ["; ".join(r.cues) for r in rules],
    })
    corrected = load_corrections()
    out["Corrected Type"] = out["Id"].map(corrected).fillna("")
    out["Message Type"] = np.where(out["Corrected Type"] != "", out["Corrected Type"], out["Rule Type"])
    return out


def load_corrections() -> dict:
    if not REVIEW_PATH.exists():
        return {}
    rev = pd.read_csv(REVIEW_PATH, dtype=str).fillna("")
    rev = rev[rev["Corrected Type"].str.strip() != ""]
    bad = set(rev["Corrected Type"].str.strip()) - set(MESSAGE_TYPES)
    if bad:
        raise ValueError(f"Unknown Corrected Type value(s) in {REVIEW_PATH.name}: {sorted(bad)}. "
                         f"Use one of: {MESSAGE_TYPES}")
    return {int(i): t.strip() for i, t in zip(rev["Id"], rev["Corrected Type"])}


def export_review_csv(df: pd.DataFrame, path: Path = REVIEW_PATH) -> pd.DataFrame:
    """Write the review file; existing hand corrections are kept."""
    lab = label_dataset(df)
    lab[["Id", "Invitation Type", "Incoming Msg", "Rule Type", "Rule Cues", "Corrected Type"]].to_csv(
        path, index=False, encoding="utf-8")
    return lab


# ---------------- prediction: classifier with rule fallback ----------------
@dataclass
class MessageTypeResult:
    type: str
    confidence: float
    source: str                 # "classifier" or "rules"
    cues: list[str]
    rule: str
    probs: dict = field(default_factory=dict)
    why: str = ""

    @property
    def routed_to(self) -> str:
        return "Decision" if self.type in DECISION_TYPES else "Reaction"


def predict_message_type(message: str, model=None) -> MessageTypeResult:
    rl = rule_label(message)
    if model is None:
        return MessageTypeResult(rl.type, 1.0, "rules", rl.cues, rl.rule, why="No classifier trained — rules used.")
    from .models import predict_proba_safe  # local import avoids a cycle
    probs, classes, _ = predict_proba_safe(model, pd.DataFrame({"Incoming Msg": [message]}))
    p = dict(zip([str(c) for c in classes], map(float, probs[0])))
    best = max(p, key=p.get)
    if rl.type not in p and rl.cues:
        return MessageTypeResult(rl.type, 1.0, "rules", rl.cues, rl.rule, p,
                                 f"Rules found a {rl.type} cue; the classifier has too few {rl.type} examples "
                                 "to predict it.")
    if p[best] < CONFIDENCE_THRESHOLD:
        return MessageTypeResult(rl.type, p.get(rl.type, 0.0), "rules", rl.cues, rl.rule, p,
                                 f"Classifier unsure ({best} {p[best]:.0%} < {CONFIDENCE_THRESHOLD:.0%}) — "
                                 "fell back to rules.")
    return MessageTypeResult(best, p[best], "classifier", rl.cues, rl.rule, p,
                             f"Classifier confident ({p[best]:.0%}).")
