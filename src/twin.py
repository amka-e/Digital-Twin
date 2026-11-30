"""The twin itself: classifiers + retrieval. No text is ever generated.

1. The four saved classifiers predict Decision, Style, Length and Continuation.
2. The reply is RETRIEVED: among Sean's real past replies with the predicted
   Decision (preferring the same relationship group), we return the ones whose
   original incoming message is most similar (TF-IDF cosine) to the new message.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .data import TARGETS, make_input_frame, relationship_group, strip_quotes
from .models import predict_proba_safe

MIN_SAME_GROUP = 3


@dataclass
class TwinResponse:
    predictions: dict            # key -> {"label", "probs": {class: p}, "kind"}
    replies: list[dict]          # top-k retrieved replies with scores
    group: str
    notes: list[str] = field(default_factory=list)

    @property
    def reply(self) -> str:
        return self.replies[0]["reply"] if self.replies else ""


class TwinEngine:
    def __init__(self, df: pd.DataFrame, models: dict):
        self.df = df.reset_index(drop=True)
        self.models = models
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.matrix = normalize(self.vectorizer.fit_transform(self.df["Incoming Msg"].astype(str)))

    # ---------- classification ----------
    def predict(self, X: pd.DataFrame) -> dict:
        out = {}
        for key, pipe in self.models.items():
            probs, classes, kind = predict_proba_safe(pipe, X)
            classes = [str(c) for c in classes]
            p = probs[0]
            out[key] = {
                "label": classes[int(np.argmax(p))],
                "probs": {c: float(v) for c, v in zip(classes, p)},
                "kind": kind,
                "target": TARGETS[key]["label"],
            }
        return out

    # ---------- retrieval ----------
    def retrieve(self, message: str, decision: str, relationship: str, k: int = 3,
                 exclude_ids: tuple = ()) -> tuple[list[dict], list[str]]:
        q = normalize(self.vectorizer.transform([strip_quotes(message)]))
        sims = (self.matrix @ q.T).toarray().ravel()
        group = relationship_group(relationship)
        notes = []

        pool = (self.df["Decision"] == decision) & (~self.df["Id"].isin(exclude_ids))
        same = pool & (self.df["Relationship Group"] == group)
        if same.sum() >= MIN_SAME_GROUP:
            ranked = self._rank(sims, same, k)
            if len(ranked) < k:
                ranked += self._rank(sims, pool & ~same, k - len(ranked))
            notes.append(f"Searched {int(same.sum())} past '{decision}' replies to the {group} group first.")
        else:
            ranked = self._rank(sims, pool, k)
            notes.append(f"Too few '{decision}' replies for the {group} group; searched all {int(pool.sum())}.")

        replies = []
        for i in ranked:
            row = self.df.iloc[i]
            replies.append({
                "reply": row["Actual Res Msg"], "score": float(sims[i]),
                "matched_incoming": row["Incoming Msg"], "relationship": row["Relationship"],
                "same_group": row["Relationship Group"] == group, "id": int(row["Id"]),
                "style": row["Communication Style"], "length": row["Response Length"],
            })
        return replies, notes

    @staticmethod
    def _rank(sims: np.ndarray, mask: pd.Series, k: int) -> list[int]:
        idx = np.where(mask.to_numpy())[0]
        return idx[np.argsort(-sims[idx], kind="stable")][:k].tolist()

    # ---------- full pipeline ----------
    def respond(self, record: dict, k: int = 3, exclude_ids: tuple = ()) -> TwinResponse:
        X = make_input_frame(record)
        preds = self.predict(X)
        replies, notes = self.retrieve(record["Incoming Msg"], preds["decision"]["label"],
                                       record["Relationship"], k=k, exclude_ids=exclude_ids)
        return TwinResponse(predictions=preds, replies=replies,
                            group=relationship_group(record["Relationship"]), notes=notes)

    def record_from_row(self, row: pd.Series) -> dict:
        return {
            "Relationship": row["Relationship"], "Invitation Type": row["Invitation Type"],
            "Event Hype": row["Event Hype"], "Importance": row["Importance"],
            "Event Size": float(row["Event Size"]),
            "Estimated Cost": float(row["Estimated Cost"]) if row["has_cost"] else np.nan,
            "Time": row["Time"], "Status": row["Status"], "Context": row["Context"],
            "Incoming Msg": row["Incoming Msg"],
        }
