"""Email twin — CONCEPT PROTOTYPE.

All emails below are fictional and hand-written for illustration. Nothing here is
trained: features come from transparent regex rules, the decision from an ordered
rule list, and the draft from a fixed template with slots filled in. A real
version would replace the rules with the same TF-IDF + classifier + retrieval
pipeline used for texts, trained on consented, anonymized emails.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

DEMO_TODAY = date(2026, 11, 30)  # a Monday — fixed so the demo is reproducible
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# Sean's mock calendar for the demo: day offset from DEMO_TODAY -> what's booked
CALENDAR = {
    0: "Evening: exam prep (blocked)",
    3: "Free after 1:00 pm",
    5: "Work shift 9:00 am – 5:00 pm",
}
BUSY_WHEN = {("tonight", 0), ("saturday", 5)}

EMAILS = [
    {
        "id": "prof_meeting", "from_name": "Dr. Dana Whitfield", "from_addr": "d.whitfield@university.example",
        "role": "Professor", "subject": "Quick meeting about your project proposal", "received": "Mon 9:12 am",
        "body": "Hi Sean,\n\nI read your group's proposal for the digital twin project and have a few questions "
                "about the data collection. Are you available to meet Thursday at 2:00 pm in my office?\n\n"
                "Please let me know.\n\nBest,\nDr. Whitfield",
    },
    {
        "id": "ta_deadline", "from_name": "Jordan Lee (TA)", "from_addr": "jlee.ta@university.example",
        "role": "Teaching Assistant", "subject": "Reminder: Assignment 3 due Friday 11:59 pm", "received": "Mon 10:40 am",
        "body": "Hi everyone,\n\nFriendly reminder that Assignment 3 is due Friday at 11:59 pm. Late submissions "
                "lose 10% per day.\n\nPlease confirm your group members by Wednesday so I can set up the "
                "submission groups.\n\nThanks,\nJordan",
    },
    {
        "id": "recruiter", "from_name": "Priya Shah", "from_addr": "priya.shah@northwind-analytics.example",
        "role": "Recruiter", "subject": "Data analyst internship — interested?", "received": "Mon 11:05 am",
        "body": "Hi Sean,\n\nI came across your profile and think you could be a great fit for a summer "
                "internship on our analytics team. Would you be interested in learning more about the "
                "opportunity?\n\nBest regards,\nPriya Shah\nTalent Partner, Northwind Analytics",
    },
    {
        "id": "partner_help", "from_name": "Maya Chen", "from_addr": "maya.chen@student.example",
        "role": "Project partner", "subject": "Can you take the slides tonight?", "received": "Mon 1:30 pm",
        "body": "Hey Sean,\n\nI'm swamped with my other course this week. Could you take the results slides "
                "and the data cleaning section tonight? We need it before Wednesday's check-in.\n\nThank you!!\nMaya",
    },
    {
        "id": "extension", "from_name": "Dr. Dana Whitfield", "from_addr": "d.whitfield@university.example",
        "role": "Professor", "subject": "Re: Extension request — lab report", "received": "Mon 2:02 pm",
        "body": "Hi Sean,\n\nI've approved your extension for the lab report. The new deadline is Monday, "
                "December 7 at 11:59 pm.\n\nGood luck with your exams.\n\nDr. Whitfield",
    },
    {
        "id": "admin", "from_name": "Student Services", "from_addr": "noreply@university.example",
        "role": "Administration", "subject": "Library hours during the exam period", "received": "Mon 3:15 pm",
        "body": "Dear students,\n\nThe main library will be open 24 hours from December 1 to December 18 during "
                "the exam period. Quiet floors remain quiet zones.\n\nNo action is required.\n\nStudent Services",
    },
    {
        "id": "club", "from_name": "Alex Kim", "from_addr": "alex.kim@badmintonclub.example",
        "role": "Club president", "subject": "Volunteers needed Saturday", "received": "Mon 4:48 pm",
        "body": "Hi Sean!\n\nWe're running a booth at the campus winter fair. Could you volunteer at our booth "
                "this Saturday from 9 am to 5 pm? Let me know by Thursday.\n\nCheers,\nAlex",
    },
]

URGENCY_WORDS = ["urgent", "asap", "as soon as possible", "deadline", "due", "late", "reminder", "tonight",
                 "today", "tomorrow", "eod", "immediately"]
REQUEST_PATTERNS = [r"\bcould you\b", r"\bcan you\b", r"\bwould you\b", r"\bare you available\b",
                    r"\bplease (?:confirm|send|submit|let me know|reply)\b", r"\blet me know\b",
                    r"\bwould you be interested\b"]
APPROVAL_WORDS = ["approved", "granted", "confirmed your", "accepted your"]
NO_REPLY_WORDS = ["no action is required", "no action required", "do not reply", "noreply"]
TASK_WORDS = ["take", "finish", "review", "help", "write", "section", "slides"]
EVENT_WORDS = ["volunteer", "attend", "booth", "event", "join", "come"]
FORMAL_ROLES = {"Professor", "Teaching Assistant", "Recruiter", "Administration"}

TIME_RE = re.compile(r"\b(\d{1,2}(?::\d{2})?\s?(?:am|pm))\b", re.I)
MONTH_RE = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|"
                      r"december)\s+(\d{1,2})\b", re.I)


@dataclass
class EmailAnalysis:
    sender_role: str
    urgency_hits: list[str]
    deadlines: list[dict]
    requests: list[str]
    decision: str
    rule: str
    urgency: str
    draft: str
    tone: str
    calendar_notes: list[str] = field(default_factory=list)


def _day_offset(word: str) -> int | None:
    word = word.lower()
    if word in ("today", "tonight"):
        return 0
    if word == "tomorrow":
        return 1
    if word in WEEKDAYS:
        return (WEEKDAYS.index(word) - DEMO_TODAY.weekday()) % 7 or 7
    return None


def detect_deadlines(text: str) -> list[dict]:
    found, low = [], text.lower()
    months = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
              "october", "november", "december"]
    for m in MONTH_RE.finditer(text):  # explicit dates first so they win de-duplication
        d = date(DEMO_TODAY.year, months.index(m.group(1).lower()) + 1, int(m.group(2)))
        if d < DEMO_TODAY:
            d = date(d.year + 1, d.month, d.day)
        found.append({"text": m.group(0), "days": (d - DEMO_TODAY).days, "date": d.strftime("%a %b %d"), "key": "date"})
    for word in ["today", "tonight", "tomorrow"] + WEEKDAYS:
        for m in re.finditer(rf"\b{word}(?:'s)?\b", low):
            off = _day_offset(word)
            tail = TIME_RE.search(text[m.end(): m.end() + 25])
            found.append({"text": word.capitalize() + (f" {tail.group(1)}" if tail else ""), "days": off,
                          "date": (DEMO_TODAY + timedelta(days=off)).strftime("%a %b %d"), "key": word})
    uniq = {}
    for f in found:
        uniq.setdefault(f["date"], f)
    return sorted(uniq.values(), key=lambda f: f["days"])


def analyze(email: dict) -> EmailAnalysis:
    text = email["body"]
    low = (email["subject"] + " " + text).lower()
    urgency_hits = sorted({w for w in URGENCY_WORDS if re.search(rf"\b{re.escape(w)}\b", low)})
    requests = sorted({m.group(0) for p in REQUEST_PATTERNS for m in re.finditer(p, text.lower())})
    deadlines = detect_deadlines(email["subject"] + " " + text)
    role = email["role"]
    tone = "Formal" if role in FORMAL_ROLES else "Friendly"

    soonest = min((d["days"] for d in deadlines), default=None)
    score = len(urgency_hits) + (2 if soonest is not None and soonest <= 1 else 1 if soonest is not None and soonest <= 3 else 0)
    urgency = "High" if score >= 4 else "Medium" if score >= 2 else "Low"

    conflicts = [d for d in deadlines if (d["key"], d["days"]) in BUSY_WHEN]
    cal_notes = [f"{d['date']}: {CALENDAR[d['days']]}" for d in deadlines if d["days"] in CALENDAR]

    if any(w in low for w in APPROVAL_WORDS):
        decision, rule = "Reply-Accept", "Approval detected → acknowledge and confirm the new terms"
    elif any(w in low for w in NO_REPLY_WORDS) or (not requests and "?" not in text):
        decision, rule = "No reply needed", "No request phrase or question, or explicitly 'no action required'"
        urgency = "Low"
    elif conflicts and any(w in low for w in EVENT_WORDS) and not any(w in low for w in ["slides", "section"]):
        decision, rule = "Reply-Decline", f"Event request clashes with calendar ({conflicts[0]['date']})"
    elif conflicts:
        decision, rule = "Reply-Delay", f"Task request clashes with calendar ({conflicts[0]['date']}) → offer later time"
    elif requests and not deadlines and "interested" in low:
        decision, rule = "Reply-Clarify", "Open-ended request with no details or date → ask for specifics"
    else:
        decision, rule = "Reply-Accept", "Clear request, no calendar conflict"

    return EmailAnalysis(sender_role=role, urgency_hits=urgency_hits, deadlines=deadlines, requests=requests,
                         decision=decision, rule=rule, urgency=urgency, tone=tone, calendar_notes=cal_notes,
                         draft=fill_template(email, decision, tone, conflicts or deadlines))


TEMPLATES = {
    ("Reply-Accept", "Formal"): "Dear {name},\n\nThank you for your email. {accept_line}\n\nBest regards,\nSean",
    ("Reply-Accept", "Friendly"): "Hey {first},\n\n{accept_line}\n\nSean",
    ("Reply-Decline", "Formal"): "Dear {name},\n\nThank you for thinking of me. Unfortunately I'm not available "
                                 "{when}. I'd be glad to help another time.\n\nBest regards,\nSean",
    ("Reply-Decline", "Friendly"): "Hey {first},\n\nThanks for asking! I can't make it {when} — I'm already booked. "
                                   "Count me in for the next one though.\n\nSean",
    ("Reply-Delay", "Formal"): "Dear {name},\n\nThank you — I can do this, but not {when}. Could I get it to you "
                               "by {later}?\n\nBest regards,\nSean",
    ("Reply-Delay", "Friendly"): "Hey {first},\n\nI got you, but I can't do it {when}. I'll have it done by {later} "
                                 "— still before the deadline.\n\nSean",
    ("Reply-Clarify", "Formal"): "Dear {name},\n\nThank you for reaching out — I'm interested. Could you share more "
                                 "details about the role (responsibilities, location, dates and timeline)?\n\n"
                                 "Best regards,\nSean",
    ("Reply-Clarify", "Friendly"): "Hey {first},\n\nSounds interesting — can you send me a bit more detail?\n\nSean",
}


def fill_template(email: dict, decision: str, tone: str, deadlines: list[dict]) -> str:
    if decision == "No reply needed":
        return "(No draft — this email needs no reply. Suggested action: archive.)"
    full = email["from_name"].split(" (")[0]
    name = f"Dr. {full.split()[-1]}" if full.startswith("Dr.") else full
    first = full.split()[0] if not full.startswith("Dr.") else name
    when = deadlines[0]["text"].lower() if deadlines else "at that time"
    if deadlines and deadlines[0]["key"] in WEEKDAYS:
        when = "on " + deadlines[0]["text"]
    later = (DEMO_TODAY + timedelta(days=1)).strftime("tomorrow (%a) afternoon")
    body = email["body"].lower()
    if "approved" in body:
        new = next((d for d in deadlines if d["key"] == "date"), None)
        accept_line = (f"I really appreciate the extension and will submit the lab report by "
                       f"{new['text'] if new else 'the new deadline'}.")
    elif "available" in body or "meet" in body:
        accept_line = f"{deadlines[0]['text']} works for me — I'll see you then." if deadlines else "That works for me."
    elif "confirm" in body:
        accept_line = ("Confirming my group members: [member 1], [member 2], [member 3]. "
                       "We'll submit before the deadline.")
    else:
        accept_line = "Happy to help with this."
    return TEMPLATES[(decision, tone)].format(name=name, first=first, when=when, later=later, accept_line=accept_line)
