"""The twin itself: Message Type -> routed classifiers -> retrieval. No text is ever generated.

1. Message Type (classifier + rule fallback, src/message_type.py).
2. Routing:
   * Invitation / Request/Favor / Question -> Decision model (Accept / Reject / Delay)
   * Statement-News / Statement-Emotional / Banter/Joke / Greeting/Check-in -> Reaction
     (Hype, Sympathy, ...; rule-based until real statement data exists). Decision = N/A.
   Style, Response Length and Conversation Continuation are predicted for every type,
   with the text-only model when no context is given and the full model otherwise.
3. The reply is RETRIEVED from Sean's real past replies:
   pool = same Message Type + same Decision/Reaction; if that has < 3 replies, widen step by
   step (same Decision only, then the whole corpus). Inside the pool replies are ranked by the
   tuned hybrid score: message similarity + predicted style/length + same relationship group
   - a penalty for replies full of details from another conversation.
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

from .data import (CONTEXT_INPUTS, STYLE_MODEL_COL, TARGETS, UNKNOWN, is_unknown, make_input_frame,
                   relationship_group, strip_quotes)
from .message_type import DECISION_TYPES, REACTION_TYPES, MessageTypeResult, predict_message_type
from .models import MODELS_DIR, predict_proba_safe
from .reaction import ReactionResult, predict_reaction

RETRIEVAL_PATH = MODELS_DIR / "retrieval.json"
CONTEXT_FIELDS = ["Invitation Type", "Context", "Status", "Time"]
MIN_POOL = 3
NA_DECISION = "N/A (statement)"

# Defaults; overwritten by the tuned weights in models/retrieval.json when it exists.
DEFAULT_WEIGHTS = {"msg": 1.0, "context": 0.0, "style": 0.1, "length": 0.0, "group": 0.2, "specific": 0.8}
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


def text_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


def load_weights() -> dict:
    if RETRIEVAL_PATH.exists():
        return {**DEFAULT_WEIGHTS, **json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8")).get("weights", {})}
    return dict(DEFAULT_WEIGHTS)


def all_context_unknown(record: dict) -> bool:
    return all(is_unknown(record.get(c)) for c in CONTEXT_INPUTS)


def candidate_pool(types: np.ndarray, decisions: np.ndarray, reactions: np.ndarray, base: np.ndarray,
                   message_type: str, routed_label: str, is_statement: bool) -> tuple[np.ndarray, str, int]:
    """Return (mask, description, tier). Tier 0 = exact filter, higher = widened."""
    route_col = reactions if is_statement else decisions
    route_name = "Reaction" if is_statement else "Decision"
    tiers = [(base & (types == message_type) & (route_col == routed_label),
              f"same Message Type ({message_type}) + same {route_name} ({routed_label})")]
    if is_statement:
        tiers.append((base & (types == message_type), f"same Message Type ({message_type})"))
    else:
        tiers.append((base & (decisions == routed_label), f"same Decision ({routed_label}), any invite/request type"))
    tiers.append((base.copy(), "whole corpus (filtered pool had fewer than 3 replies)"))
    for n, (mask, desc) in enumerate(tiers):
        if mask.sum() >= MIN_POOL:
            return mask, desc, n
    return tiers[-1][0], tiers[-1][1], len(tiers) - 1


@dataclass
class TwinResponse:
    predictions: dict                 # key -> {"label", "probs", "kind", "target"}
    message_type: MessageTypeResult
    reaction: ReactionResult | None
    replies: list[dict]
    group: str
    context_mode: str                 # "text only" or "text + context"
    pool: str = ""
    pool_tier: int = 0
    notes: list[str] = field(default_factory=list)
    warning: str = ""

    @property
    def reply(self) -> str:
        return self.replies[0]["reply"] if self.replies else ""

    @property
    def is_statement(self) -> bool:
        return self.message_type.type in REACTION_TYPES

    @property
    def decision_label(self) -> str:
        return NA_DECISION if self.is_statement else self.predictions["decision"]["label"]

    @property
    def routed_label(self) -> str:
        return self.reaction.label if self.is_statement else self.predictions["decision"]["label"]


class TwinEngine:
    def __init__(self, df: pd.DataFrame, models: dict, text_models: dict | None = None,
                 message_type_model=None, reaction_model=None, weights: dict | None = None):
        self.df = df.reset_index(drop=True)
        self.models = models
        self.text_models = text_models or {}
        self.message_type_model = message_type_model
        self.reaction_model = reaction_model
        self.weights = weights or load_weights()
        self.vectorizer = text_vectorizer()
        self.matrix = normalize(self.vectorizer.fit_transform(self.df["Incoming Msg"].astype(str)))
        self._ctx = {c: self.df[c].astype(str).to_numpy() for c in CONTEXT_FIELDS}
        self._style = self.df[STYLE_MODEL_COL].astype(str).to_numpy()
        self._length = self.df["Response Length"].astype(str).to_numpy()
        self._group = self.df["Relationship Group"].astype(str).to_numpy()
        self._decision = self.df["Decision"].astype(str).to_numpy()
        self._type = self.df["Message Type"].astype(str).to_numpy()
        reaction = self.df["Reaction"] if "Reaction" in self.df else pd.Series("", index=self.df.index)
        self._reaction = reaction.fillna("").astype(str).to_numpy()
        self._ids = self.df["Id"].to_numpy()
        self.reply_tokens = [tokens(r) for r in self.df["Actual Res Msg"]]
        counts = Counter(t for toks in self.reply_tokens for t in toks)
        self.rare_tokens = {t for t, c in counts.items() if c == 1}
        self.n_statement_rows = int((self._reaction != "").sum())  # real statement rows (with a Reaction label)

    # ---------- classification ----------
    def predict(self, record: dict) -> tuple[dict, str]:
        text_only = all_context_unknown(record) and len(self.text_models) == len(TARGETS)
        models = self.text_models if text_only else self.models
        X = make_input_frame(record)
        out = {}
        for key, pipe in models.items():
            probs, classes, kind = predict_proba_safe(pipe, X)
            classes = [str(c) for c in classes]
            p = probs[0]
            out[key] = {"label": classes[int(np.argmax(p))], "probs": {c: float(v) for c, v in zip(classes, p)},
                        "kind": kind, "target": TARGETS[key]["label"]}
        return out, ("text only" if text_only else "text + context")

    # ---------- retrieval ----------
    def score(self, message: str, record: dict, style: str, length: str, weights: dict | None = None):
        w = weights or self.weights
        q = normalize(self.vectorizer.transform([strip_quotes(message)]))
        msg = (self.matrix @ q.T).toarray().ravel()
        ctx = np.mean([self._ctx[c] == str(record.get(c)) for c in CONTEXT_FIELDS], axis=0)
        group = relationship_group(record.get("Relationship"))
        same_group = (self._group == group) if group not in ("Other",) else np.zeros(len(self._group), bool)
        qtok = tokens(message)
        roots = situation_roots(record)
        spec = np.array([specificity(t, self.rare_tokens, qtok, roots) for t in self.reply_tokens])
        comps = {"msg": msg, "context": ctx, "style": (self._style == style).astype(float),
                 "length": (self._length == length).astype(float), "group": same_group.astype(float),
                 "specific": spec}
        scores = sum(w[k] * comps[k] for k in comps if k != "specific") - w["specific"] * spec
        return scores, comps

    def retrieve(self, message: str, record: dict, message_type: str, routed_label: str, is_statement: bool,
                 style: str, length: str, k: int = 3, exclude_ids=(), weights: dict | None = None):
        scores, comps = self.score(message, record, style, length, weights)
        professor = relationship_group(record.get("Relationship")) == "Professional"
        base = (self._group == "Professional") == professor  # never answer a professor with a friend's reply
        if exclude_ids:
            base &= ~np.isin(self._ids, list(exclude_ids))
        pool, desc, tier = candidate_pool(self._type, self._decision, self._reaction, base, message_type,
                                          routed_label, is_statement)
        idx = np.where(pool)[0]
        top = idx[np.argsort(-scores[idx], kind="stable")][:k]
        out = []
        for i in top:
            row = self.df.iloc[i]
            why = [f"message similarity {comps['msg'][i]:.2f}"]
            if comps["style"][i]:
                why.append(f"same style as predicted ({row[STYLE_MODEL_COL]})")
            if comps["length"][i]:
                why.append(f"same length ({row['Response Length']})")
            if comps["group"][i]:
                why.append(f"same relationship group ({row['Relationship Group']})")
            why.append("reusable (no off-topic details)" if comps["specific"][i] == 0
                       else f"{comps['specific'][i]:.0%} off-topic details (penalised)")
            out.append({
                "reply": row["Actual Res Msg"], "score": float(scores[i]), "msg_sim": float(comps["msg"][i]),
                "specificity": float(comps["specific"][i]), "matched_incoming": row["Incoming Msg"],
                "relationship": row["Relationship"], "id": int(row["Id"]), "decision": row["Decision"],
                "message_type": row["Message Type"], "style": row["Communication Style"],
                "length": row["Response Length"], "why": why,
            })
        return out, desc, tier

    # ---------- full pipeline ----------
    def respond(self, record: dict, k: int = 3, exclude_ids=(), weights: dict | None = None) -> TwinResponse:
        msg = record["Incoming Msg"]
        mt = predict_message_type(msg, self.message_type_model)
        preds, mode = self.predict(record)
        reaction = None
        if mt.type in REACTION_TYPES:
            reaction = predict_reaction(msg, mt.type, self.reaction_model)
            routed, is_statement = reaction.label, True
        else:
            routed, is_statement = preds["decision"]["label"], False
        replies, pool, tier = self.retrieve(msg, record, mt.type, routed, is_statement, preds["style"]["label"],
                                            preds["length"]["label"], k=k, exclude_ids=exclude_ids, weights=weights)
        warning = ""
        if is_statement and tier > 0:
            warning = (f"Not enough real statement replies from Sean yet ({self.n_statement_rows} labeled statement "
                       "rows), so these are his closest replies to other kinds of messages — low confidence. "
                       "Add his real statement replies to data/statements_template.csv to fix this.")
        elif tier == 2:
            warning = "Very few matching replies — searched the whole corpus, so the match may be weak."
        notes = [f"Searched: {pool}."]
        return TwinResponse(predictions=preds, message_type=mt, reaction=reaction, replies=replies,
                            group=relationship_group(record.get("Relationship")), context_mode=mode, pool=pool,
                            pool_tier=tier, notes=notes, warning=warning)

    def record_from_row(self, row: pd.Series) -> dict:
        return {
            "Relationship": row["Relationship"], "Invitation Type": row["Invitation Type"],
            "Event Hype": row["Event Hype"], "Importance": row["Importance"],
            "Event Size": float(row["Event Size"]),
            "Estimated Cost": float(row["Estimated Cost"]) if row["has_cost"] else 0.0,
            "Time": row["Time"], "Status": row["Status"], "Context": row["Context"],
            "Incoming Msg": row["Incoming Msg"],
        }


__all__ = ["TwinEngine", "TwinResponse", "NA_DECISION", "UNKNOWN", "DECISION_TYPES", "REACTION_TYPES"]
