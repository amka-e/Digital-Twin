"""Rule-based message-intent detection (dialogue acts). No generation, no learning.

Every incoming text is sorted into one of three intents:
  * invitation  — an invite, request or favour (what the dataset is made of):
                  the Decision classifier + retrieval pipeline answers it.
  * check_in    — a "how are you / how was it / wyd" question about Sean.
  * statement   — the sender is telling Sean something (news, thanks, an update…).
                  Accept/Reject makes no sense here, so the twin picks a reaction.
Statements and check-ins also get a subtype that decides which kind of reply fits.
The rules are ordered and every decision lists the cue that fired, so the result
can be explained on screen.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INTENT_LABELS = {
    "invitation": "Invitation / request",
    "check_in": "Check-in question",
    "statement": "Statement",
}

SUBTYPE_LABELS = {
    "invite": "Invite or request",
    "check_in": "Asking how Sean is",
    "good_news": "Good news",
    "bad_news": "Bad news / venting",
    "thanks": "Thanks",
    "wishes": "Wishes (birthday, good luck, congrats)",
    "apology": "Apology",
    "greeting": "Greeting",
    "goodbye": "Goodbye / good night",
    "affection": "Affection",
    "offer": "Offer / treat",
    "update": "Update / logistics",
    "banter": "Joke / banter",
    "general": "General statement",
}

# --- cues that make a message an invitation or request (checked first) ---
INVITE_PATTERNS = [
    r"\bwann?a\b", r"\bwant to\b", r"\bdown (?:to|for)\b", r"\bcome\b", r"\bjoin\b", r"\blet'?s\b",
    r"\b(?:can|could|would|will) (?:you|u)\b", r"\bare (?:you|u) (?:free|available|down|coming|around)\b",
    r"\b(?:r|are) u free\b", r"\bget on+\b", r"\bhop on\b", r"\b(?:we|you|u) (?:should|shd)\b",
    r"\bbooked\b", r"\bmeet (?:me|up)\b", r"\bplay\b", r"\bhelp me\b", r"\blmk if\b", r"\bcall me\b",
    r"\bcall+\b(?! (?:you|u) later)", r"\bpick me up\b", r"\bbring\b", r"\bwe (?:can|could)\b",
    r"\bcan i\b", r"\btalk to me\b", r"\bplan\b",
]
EVENT_WORDS = [
    "val", "valorant", "rank up", "badminton", "gym", "party", "show", "event", "drop-in", "drop-ins",
    "free play", "court", "movie", "dinner", "lunch", "food", "eat", "study", "ktv", "club", "shopping",
]
CHECK_IN_PATTERNS = [
    r"\bhow (?:are|r) (?:you|u)\b", r"\bhow'?s it going\b", r"\bhow was\b", r"\bhow did\b", r"\bwyd\b",
    r"\bwhat(?:'re| are) (?:you|u) doing\b", r"\bwhat'?s up\b", r"\bwassup\b", r"\bsup\b",
    r"\b(?:you|u) good\??", r"\bhow'?s (?:the|your|ur)\b", r"\bhow is (?:the|your|ur)\b",
]

# --- statement subtypes, in priority order: first match wins ---
STATEMENT_RULES = [
    ("thanks", [r"\bthank", r"\bthx\b", r"\bty\b", r"\bappreciate", r"\btysm\b"]),
    ("wishes", [r"\bhappy (?:birthday|bday|new year|holidays|thanksgiving)\b", r"\bhbd\b", r"\bgood luck\b",
                r"\bcongrat", r"\bmerry\b", r"\bbest of luck\b", r"\bget well\b"]),
    ("apology", [r"\bsorry\b", r"\bsry\b", r"\bmy bad\b", r"\bapolog"]),
    ("offer", [r"\bi got (?:you|u)\b", r"\bmy treat\b", r"\bon me\b", r"\bi'?ll pay\b", r"\bi'?ll cover\b"]),
    ("good_news", [r"\bgot (?:the|an?|into|accepted)\b", r"\bpassed\b", r"\bwon\b", r"\baced\b",
                   r"\baccepted\b", r"\bapproved\b", r"\bpromot", r"\bhired\b", r"\boffer letter\b",
                   r"\bguess what\b", r"\blet'?s go+\b", r"\bfinally\b", r"\bi did it\b", r"\bnailed\b"]),
    ("bad_news", [r"\bfailed\b", r"\bsick\b", r"\btired\b", r"\bexhausted\b", r"\bstress", r"\bsad\b",
                  r"\bbad day\b", r"\bworst\b", r"\blost\b", r"\bbroke up\b", r"\bugh+\b", r"\bhate\b",
                  r"\bcan'?t sleep\b", r"\bso bad\b", r"\bwas bad\b", r"\bhurt", r"\binjur", r"\bdied\b", r"\bfml\b", r"\bso done\b"]),
    ("affection", [r"\bmiss (?:you|u)\b", r"\blove (?:you|u)\b", r"\bily\b", r"\bproud of (?:you|u)\b",
                   r"\bthinking (?:of|about) (?:you|u)\b"]),
    ("goodbye", [r"\bgood ?night\b", r"\bgn\b", r"\bnight night\b", r"\bttyl\b", r"\bbye\b",
                 r"\bsee (?:you|u|ya)\b", r"\btalk later\b", r"\bgoing to (?:bed|sleep)\b"]),
    ("update", [r"\bi'?m (?:outside|here|downstairs|at|on my way|almost)\b", r"\bomw\b", r"\brunning late\b",
                r"\b\d+ ?min", r"\bcancel+ed\b", r"\bmoved to\b", r"\bpostponed\b", r"\bfyi\b",
                r"\breminder\b", r"\bjust (?:got|arrived|landed|left)\b", r"\bheads up\b", r"\bbe there\b",
                r"\bi'?ll be\b", r"\bleaving\b"]),
    ("greeting", [r"^(?:hey+|hi+|hello+|yo+|heyy+|hii+|good morning|morning|gm)\b[\s!.]*$",
                  r"^(?:hey+|hi+|hello+|yo+)\s+\w+[\s!.]*$"]),
    ("banter", [r"\blo+l\b", r"\blma+o+\b", r"\bhaha", r"\bdead\b", r"\bbruh\b", r"💀", r"😂"]),
]

QUESTION_START = re.compile(r"^(?:do|does|did|is|are|r|was|were|will|would|can|could|should|have|has|"
                            r"what|when|where|who|why|which|how)\b", re.I)


@dataclass
class Intent:
    intent: str                       # invitation | check_in | statement
    subtype: str                      # key of SUBTYPE_LABELS
    cues: list[str] = field(default_factory=list)
    rule: str = ""

    @property
    def label(self) -> str:
        return INTENT_LABELS[self.intent]

    @property
    def subtype_label(self) -> str:
        return SUBTYPE_LABELS[self.subtype]

    @property
    def is_statement(self) -> bool:
        return self.intent != "invitation"


def _hits(patterns, text):
    out = []
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            out.append(m.group(0).strip())
    return out


def detect_intent(message: str) -> Intent:
    text = " ".join(str(message).strip().split())
    low = text.lower()

    check = _hits(CHECK_IN_PATTERNS, low)
    invite = _hits(INVITE_PATTERNS, low)
    events = [w for w in EVENT_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]

    if check and not invite:
        return Intent("check_in", "check_in", check, "Asks how Sean is / what he's doing")
    if invite:
        return Intent("invitation", "invite", invite + events, "Invite or request phrase found")

    for subtype, patterns in STATEMENT_RULES:
        cues = _hits(patterns, low)
        if cues:
            if "?" in text and (events or subtype in ("update", "goodbye", "apology", "banter", "greeting")):
                break  # e.g. "finally free, gym?" or "sorry, can u help?" is still an invite
            return Intent("statement", subtype, cues, f"{SUBTYPE_LABELS[subtype]} cue found")

    if events:
        return Intent("invitation", "invite", events, "Mentions an activity (implied invite, e.g. 'Val?')")
    if "?" in text or QUESTION_START.search(text):
        return Intent("invitation", "invite", ["?"], "Question addressed to Sean")
    if len(text.split()) <= 2:
        return Intent("invitation", "invite", [text], "Very short ping (like 'Yorkdale') — treated as an invite")
    return Intent("statement", "general", [], "No question, request or activity — a plain statement")
