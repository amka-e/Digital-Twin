"""The twin itself: intent rules + classifiers + retrieval. No text is ever generated.

1. Intent rules decide whether the incoming text is an invitation/request, a
   check-in question, or a statement (see src/intent.py).
2. The four saved classifiers predict Decision, Style, Length and Continuation.
3. The reply is RETRIEVED, never written:
   * invitations -> Sean's real past replies with the predicted Decision, ranked by a
     hybrid score: message similarity + context match + agreement with the predicted
     style/length + same relationship group (weights tuned on training rows);
   * statements / check-ins -> the statement reply bank (data/statement_replies.csv),
     filtered by statement type and audience, ranked by similarity to each entry's
     example message.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .data import ROOT, STYLE_MODEL_COL, TARGETS, make_input_frame, relationship_group, strip_quotes
from .intent import Intent, detect_intent
from .models import MODELS_DIR, predict_proba_safe

BANK_PATH = ROOT / "data" / "statement_replies.csv"
RETRIEVAL_PATH = MODELS_DIR / "retrieval.json"
CONTEXT_FIELDS = ["Invitation Type", "Context", "Status", "Time"]

# Defaults; overwritten by the tuned weights in models/retrieval.json when it exists.
DEFAULT_WEIGHTS = {"msg": 1.0, "context": 0.3, "style": 0.1, "length": 0.1, "group": 0.1, "specific": 0.4}
# The original v1 ranking: same group first, then message similarity only.
V1_WEIGHTS = {"msg": 1.0, "context": 0.0, "style": 0.0, "length": 0.0, "group": 10.0, "specific": 0.0}

_TOKEN = re.compile(r"[a-z0-9']+")
_GENERIC = {"the", "and", "you", "for", "but", "that", "this", "with", "have", "not", "can", "are", "was",
            "its", "it's", "i'm", "i'll", "what", "how", "next", "time", "maybe", "today", "tomorrow"}


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(str(text).lower()))


# Words that fit the situation, so they never count as "too specific" (e.g. "exammm" when it's pre-exam).
CONTEXT_ROOTS = {
    "Pre-Exam": ["exam", "study", "midterm", "final", "test"], "Study": ["study", "exam", "library"],
    "Class": ["class", "lecture", "prof"], "Project": ["proj", "assignment", "deadline", "meeting"],
    "Late": ["late", "sleep", "tired", "bed", "tmr"], "Night": ["late", "sleep", "tonight", "tn", "tmr"],
    "Tired": ["tired", "sleep", "rest", "bed"], "Busy": ["busy", "work", "class", "exam", "proj"],
    "Sick": ["sick", "better", "rest"], "Weekend": ["weekend"], "Weekday": ["week"],
}


def situation_roots(record: dict | None) -> list[str]:
    if not record:
        return []
    return [r for key in (record.get("Context"), record.get("Status"), record.get("Time"))
            for r in CONTEXT_ROOTS.get(str(key), [])]


def specificity(reply_tokens: set[str], rare: set[str], query_tokens: set[str], roots=()) -> float:
    """How tied a past reply is to its own conversation: rare words (used in only one of Sean's replies)
    that neither the new message nor the situation explains. 0 = reusable ('Sure'), 1 = 3+ such words."""
    unmatched = [t for t in reply_tokens & rare
                 if t not in query_tokens and len(t) >= 3 and t not in _GENERIC
                 and not any(t.startswith(r) for r in roots)]
    return min(1.0, len(unmatched) / 3)

SOURCE_LABELS = {"sean_dataset": "Sean's real reply", "team_draft": "team draft in Sean's style"}


def text_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


def audience_for(relationship: str) -> str:
    group = relationship_group(relationship)
    return {"Professional": "professional", "Romantic": "romantic"}.get(group, "casual")


def load_weights() -> dict:
    if RETRIEVAL_PATH.exists():
        return {**DEFAULT_WEIGHTS, **json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8")).get("weights", {})}
    return dict(DEFAULT_WEIGHTS)


@dataclass
class TwinResponse:
    predictions: dict            # key -> {"label", "probs": {class: p}, "kind", "target"}
    replies: list[dict]          # top-k retrieved replies with scores
    group: str
    intent: Intent
    notes: list[str] = field(default_factory=list)

    @property
    def reply(self) -> str:
        return self.replies[0]["reply"] if self.replies else ""

    @property
    def is_statement(self) -> bool:
        return self.intent.is_statement

    @property
    def decision_label(self) -> str:
        """What to show as the Decision: Accept/Reject/Delay for invites, the reaction type otherwise."""
        return f"React · {self.intent.subtype_label}" if self.is_statement else self.predictions["decision"]["label"]


class TwinEngine:
    def __init__(self, df: pd.DataFrame, models: dict, weights: dict | None = None):
        self.df = df.reset_index(drop=True)
        self.models = models
        self.weights = weights or load_weights()
        self.vectorizer = text_vectorizer()
        self.matrix = normalize(self.vectorizer.fit_transform(self.df["Incoming Msg"].astype(str)))
        self._ctx = {c: self.df[c].astype(str).to_numpy() for c in CONTEXT_FIELDS}
        self._style = self.df[STYLE_MODEL_COL].astype(str).to_numpy()
        self._length = self.df["Response Length"].astype(str).to_numpy()
        self._group = self.df["Relationship Group"].astype(str).to_numpy()
        self._decision = self.df["Decision"].astype(str).to_numpy()
        self._ids = self.df["Id"].to_numpy()
        self.reply_tokens = [tokens(r) for r in self.df["Actual Res Msg"]]
        counts = Counter(t for toks in self.reply_tokens for t in toks)
        self.rare_tokens = {t for t, c in counts.items() if c == 1}

        self.bank = pd.read_csv(BANK_PATH).fillna("")
        self.bank_vectorizer = text_vectorizer()
        self.bank_matrix = normalize(self.bank_vectorizer.fit_transform(self.bank["example_msg"].astype(str)))

    # ---------- classification ----------
    def predict(self, X: pd.DataFrame) -> dict:
        out = {}
        for key, pipe in self.models.items():
            probs, classes, kind = predict_proba_safe(pipe, X)
            classes = [str(c) for c in classes]
            p = probs[0]
            out[key] = {"label": classes[int(np.argmax(p))], "probs": {c: float(v) for c, v in zip(classes, p)},
                        "kind": kind, "target": TARGETS[key]["label"]}
        return out

    # ---------- retrieval for invitations ----------
    def score_invitation(self, message: str, record: dict, decision: str, style: str, length: str,
                         weights: dict | None = None, exclude_ids=()) -> tuple[np.ndarray, dict, np.ndarray]:
        """Hybrid score for every past reply; returns (scores, components, eligible mask)."""
        w = weights or self.weights
        q = normalize(self.vectorizer.transform([strip_quotes(message)]))
        msg = (self.matrix @ q.T).toarray().ravel()
        ctx = np.mean([self._ctx[c] == str(record[c]) for c in CONTEXT_FIELDS], axis=0)
        group = relationship_group(record["Relationship"])
        qtok = tokens(message)
        roots = situation_roots(record)
        spec = np.array([specificity(t, self.rare_tokens, qtok, roots) for t in self.reply_tokens])
        comps = {"msg": msg, "context": ctx, "style": (self._style == style).astype(float),
                 "length": (self._length == length).astype(float), "group": (self._group == group).astype(float),
                 "specific": spec}
        scores = sum(w[k] * comps[k] for k in comps if k != "specific") - w["specific"] * spec
        eligible = self._decision == decision
        # never answer a professor with a reply written to friends, or the reverse
        eligible &= (self._group == "Professional") == (group == "Professional")
        if exclude_ids:
            eligible &= ~np.isin(self._ids, list(exclude_ids))
        if eligible.sum() == 0:
            eligible = self._decision == decision
        return scores, comps, eligible

    def retrieve(self, message: str, record: dict, decision: str, style: str, length: str, k: int = 3,
                 exclude_ids=(), weights: dict | None = None) -> list[dict]:
        scores, comps, eligible = self.score_invitation(message, record, decision, style, length, weights,
                                                        exclude_ids)
        idx = np.where(eligible)[0]
        top = idx[np.argsort(-scores[idx], kind="stable")][:k]
        group = relationship_group(record["Relationship"])
        out = []
        for i in top:
            row = self.df.iloc[i]
            out.append({
                "reply": row["Actual Res Msg"], "score": float(scores[i]), "msg_sim": float(comps["msg"][i]),
                "context_match": float(comps["context"][i]), "specificity": float(comps["specific"][i]),
                "matched_incoming": row["Incoming Msg"],
                "relationship": row["Relationship"], "same_group": row["Relationship Group"] == group,
                "id": int(row["Id"]), "style": row["Communication Style"], "length": row["Response Length"],
                "matched_context": ", ".join(str(row[c]) for c in CONTEXT_FIELDS),
                "source": "sean_dataset", "kind": "invitation",
            })
        return out

    # ---------- retrieval for statements ----------
    def retrieve_statement(self, message: str, intent: Intent, relationship: str, style: str,
                           k: int = 3) -> list[dict]:
        aud = audience_for(relationship)
        q = normalize(self.bank_vectorizer.transform([strip_quotes(message)]))
        sims = (self.bank_matrix @ q.T).toarray().ravel()
        b = self.bank
        allowed = {"professional": ["professional", "any"], "romantic": ["romantic", "casual", "any"],
                   "casual": ["casual", "any"]}[aud]
        tiers = [
            (b["subtype"] == intent.subtype) & (b["audience"].isin([aud, "any"])),
            (b["subtype"] == intent.subtype) & b["audience"].isin(allowed),
            (b["subtype"] == "general") & b["audience"].isin(allowed),
        ]
        bonus = 0.1 * (b["style"] == style).to_numpy()
        if aud == "romantic":  # casual entries are allowed, but not ones that call a partner "bro"
            ok = ~((b["audience"] == "casual") & b["reply"].str.contains(r"\bbro\b", case=False))
            tiers = [t & ok for t in tiers]
        chosen: list[int] = []
        for mask in tiers:
            idx = np.where(mask.to_numpy())[0]
            for i in idx[np.argsort(-(sims[idx] + bonus[idx]), kind="stable")]:
                # the best entry is always used; alternatives must resemble the message at least a little
                if i not in chosen and len(chosen) < k and (not chosen or sims[i] >= 0.05):
                    chosen.append(int(i))
        out = []
        for i in chosen:
            row = b.iloc[i]
            out.append({
                "reply": row["reply"], "score": float(sims[i] + bonus[i]), "msg_sim": float(sims[i]),
                "context_match": None, "matched_incoming": row["example_msg"], "relationship": row["audience"],
                "same_group": row["audience"] in (aud, "any"), "id": None, "style": row["style"],
                "length": row["length"], "matched_context": "", "source": row["source"], "kind": "statement",
                "continuation": row["continuation"],
            })
        return out

    # ---------- full pipeline ----------
    def respond(self, record: dict, k: int = 3, exclude_ids=(), weights: dict | None = None) -> TwinResponse:
        X = make_input_frame(record)
        preds = self.predict(X)
        intent = detect_intent(record["Incoming Msg"])
        group = relationship_group(record["Relationship"])
        if intent.is_statement:
            replies = self.retrieve_statement(record["Incoming Msg"], intent, record["Relationship"],
                                              preds["style"]["label"], k=k)
            notes = [f"Detected a {intent.label.lower()} ({intent.subtype_label.lower()}) — Accept/Reject doesn't "
                     f"apply, so the twin picks a reaction from the statement reply bank "
                     f"({audience_for(record['Relationship'])} audience)."]
        else:
            replies = self.retrieve(record["Incoming Msg"], record, preds["decision"]["label"],
                                    preds["style"]["label"], preds["length"]["label"], k=k,
                                    exclude_ids=exclude_ids, weights=weights)
            w = weights or self.weights
            notes = [f"Ranked Sean's past '{preds['decision']['label']}' replies by "
                     f"{w['msg']:g}×message similarity + {w['context']:g}×context match + "
                     f"{w['style']:g}×same style + {w['length']:g}×same length + {w['group']:g}×same group "
                     f"− {w['specific']:g}×too-specific details."]
        return TwinResponse(predictions=preds, replies=replies, group=group, intent=intent, notes=notes)

    def record_from_row(self, row: pd.Series) -> dict:
        return {
            "Relationship": row["Relationship"], "Invitation Type": row["Invitation Type"],
            "Event Hype": row["Event Hype"], "Importance": row["Importance"],
            "Event Size": float(row["Event Size"]),
            "Estimated Cost": float(row["Estimated Cost"]) if row["has_cost"] else np.nan,
            "Time": row["Time"], "Status": row["Status"], "Context": row["Context"],
            "Incoming Msg": row["Incoming Msg"],
        }
