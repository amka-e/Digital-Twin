"""Tune and evaluate the reply retrieval.

"Does the twin answer the way Sean does?" is measured on rows whose real reply we
know: for each row we retrieve a reply (never the row's own) and compare it to
what Sean actually wrote:
  * reply similarity — TF-IDF cosine between the retrieved and the real reply
  * style / length / decision match — does the retrieved reply have the same labels?

Protocol (no test leakage):
  * weights are tuned on TRAIN rows only, using out-of-fold classifier predictions
    and a candidate pool of train rows;
  * the held-out TEST rows are scored once with the saved classifiers' predictions,
    comparing v1 ranking (group + message similarity), the tuned hybrid ranking and
    a random reply with the predicted Decision.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .data import FEATURE_COLUMNS, STYLE_MODEL_COL, TARGETS
from .intent import detect_intent
from .models import METRICS_PATH, N_FOLDS, SEED, fit_pipeline, load_models
from .twin import CONTEXT_FIELDS, RETRIEVAL_PATH, V1_WEIGHTS, TwinEngine, situation_roots, specificity, tokens

GRID = {
    "msg": [1.0],
    "context": [0.0, 0.2, 0.5],
    "style": [0.0, 0.1, 0.3],
    "length": [0.0, 0.1, 0.3],
    "group": [0.0, 0.2],
    "specific": [0.0, 0.2, 0.4, 0.8],
}


def _oof_labels(df: pd.DataFrame, train_idx: np.ndarray, models: dict) -> dict[str, np.ndarray]:
    """Out-of-fold predictions on train rows, so tuning sees realistic (imperfect) labels."""
    X = df[FEATURE_COLUMNS].iloc[train_idx]
    out = {}
    for key, pipe in models.items():
        y = df[TARGETS[key]["column"]].astype(str).iloc[train_idx]
        pred = np.empty(len(train_idx), dtype=object)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for tr, va in skf.split(X, y):
            model = fit_pipeline(clone(pipe), X.iloc[tr], y.iloc[tr])
            pred[va] = model.predict(X.iloc[va])
        out[key] = pred.astype(str)
    return out


def _test_labels(df, test_idx, models) -> dict[str, np.ndarray]:
    X = df[FEATURE_COLUMNS].iloc[test_idx]
    return {key: pipe.predict(X).astype(str) for key, pipe in models.items()}


class _Precomputed:
    def __init__(self, engine: TwinEngine):
        df = engine.df
        self.msg = (engine.matrix @ engine.matrix.T).toarray()
        ctx = [df[c].astype(str).to_numpy() for c in CONTEXT_FIELDS]
        self.context = np.mean([a[:, None] == a[None, :] for a in ctx], axis=0)
        g = df["Relationship Group"].astype(str).to_numpy()
        self.group = (g[:, None] == g[None, :]).astype(float)
        self.prof = g == "Professional"
        self.style = df[STYLE_MODEL_COL].astype(str).to_numpy()
        self.length = df["Response Length"].astype(str).to_numpy()
        self.decision = df["Decision"].astype(str).to_numpy()
        qtoks = [tokens(m) for m in df["Incoming Msg"]]
        roots = [situation_roots(row) for row in df[["Context", "Status", "Time"]].to_dict("records")]
        self.specific = np.array([[specificity(rt, engine.rare_tokens, q, r) for rt in engine.reply_tokens]
                                  for q, r in zip(qtoks, roots)])
        rv = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        ])
        r = normalize(rv.fit_transform(df["Actual Res Msg"].astype(str)))
        self.reply_sim = (r @ r.T).toarray()


def _evaluate(pc: _Precomputed, rows: np.ndarray, pool: np.ndarray, labels: dict, weights: dict | None,
              random_baseline: bool = False) -> dict:
    sims, styles, lengths, decisions, picks = [], [], [], [], []
    pool_mask = np.zeros(len(pc.decision), dtype=bool)
    pool_mask[pool] = True
    for n, i in enumerate(rows):
        elig = pool_mask & (pc.decision == labels["decision"][n]) & (pc.prof == pc.prof[i])
        elig[i] = False
        if not elig.any():
            elig = pool_mask.copy()
            elig[i] = False
        if random_baseline:  # expected value of a uniformly random eligible reply
            j_set = np.where(elig)[0]
            sims.append(pc.reply_sim[j_set, i].mean())
            styles.append(np.mean(pc.style[j_set] == pc.style[i]))
            lengths.append(np.mean(pc.length[j_set] == pc.length[i]))
            decisions.append(np.mean(pc.decision[j_set] == pc.decision[i]))
            continue
        score = (weights["msg"] * pc.msg[i] + weights["context"] * pc.context[i]
                 + weights["style"] * (pc.style == labels["style"][n])
                 + weights["length"] * (pc.length == labels["length"][n]) + weights["group"] * pc.group[i]
                 - weights["specific"] * pc.specific[i])
        score = np.where(elig, score, -np.inf)
        j = int(np.argmax(score))
        picks.append(j)
        sims.append(pc.reply_sim[j, i])
        styles.append(pc.style[j] == pc.style[i])
        lengths.append(pc.length[j] == pc.length[i])
        decisions.append(pc.decision[j] == pc.decision[i])
    return {"reply_similarity": round(float(np.mean(sims)), 4), "style_match": round(float(np.mean(styles)), 4),
            "length_match": round(float(np.mean(lengths)), 4),
            "decision_match": round(float(np.mean(decisions)), 4), "_picks": picks}


def tune_and_evaluate(df: pd.DataFrame, metrics: dict, progress=None) -> dict:
    progress = progress or (lambda f, m: None)
    models = load_models()
    id_to_pos = {int(v): k for k, v in enumerate(df["Id"].to_numpy())}
    train_idx = np.array([id_to_pos[i] for i in metrics["meta"]["train_ids"]])
    test_idx = np.array([id_to_pos[i] for i in metrics["meta"]["test_ids"]])
    engine = TwinEngine(df, models, weights=dict(V1_WEIGHTS))
    pc = _Precomputed(engine)

    progress(0.1, "Reply retrieval: out-of-fold predictions on train rows")
    oof = _oof_labels(df, train_idx, models)

    progress(0.4, "Reply retrieval: grid search of ranking weights (train rows only)")
    combos = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    results = []
    for w in combos:
        r = _evaluate(pc, train_idx, train_idx, oof, w)
        objective = r["reply_similarity"] + 0.25 * (r["style_match"] + r["length_match"])
        results.append((objective, w, r))
    results.sort(key=lambda t: -t[0])
    best_obj, best_w, best_train = results[0]
    v1_train = _evaluate(pc, train_idx, train_idx, oof, V1_WEIGHTS)

    progress(0.8, "Reply retrieval: scoring held-out test rows")
    test_lab = _test_labels(df, test_idx, models)
    all_rows = np.arange(len(df))
    test = {
        "random": _evaluate(pc, test_idx, all_rows, test_lab, None, random_baseline=True),
        "v1": _evaluate(pc, test_idx, all_rows, test_lab, V1_WEIGHTS),
        "tuned": _evaluate(pc, test_idx, all_rows, test_lab, best_w),
    }
    examples = []
    for n, i in enumerate(test_idx):
        a, b = test["v1"]["_picks"][n], test["tuned"]["_picks"][n]
        if a != b:
            examples.append({"id": int(df["Id"].iloc[i]), "incoming": df["Incoming Msg"].iloc[i],
                             "sean": df["Actual Res Msg"].iloc[i], "v1": df["Actual Res Msg"].iloc[a],
                             "tuned": df["Actual Res Msg"].iloc[b],
                             "v1_sim": round(float(pc.reply_sim[a, i]), 3),
                             "tuned_sim": round(float(pc.reply_sim[b, i]), 3)})
    for v in test.values():
        v.pop("_picks", None)
    for v in (best_train, v1_train):
        v.pop("_picks", None)

    intents = [detect_intent(m) for m in df["Incoming Msg"]]
    retrieval = {
        "weights": best_w, "grid_size": len(combos), "objective": "reply_similarity + 0.25*(style_match + length_match)",
        "train": {"tuned": best_train, "v1": v1_train, "objective": round(best_obj, 4)},
        "test": test, "n_test": int(len(test_idx)), "examples": examples,
        "intent_check": {"n": len(df), "invitation": sum(i.intent == "invitation" for i in intents),
                         "other": [{"msg": m, "intent": i.intent, "subtype": i.subtype}
                                   for m, i in zip(df["Incoming Msg"], intents) if i.intent != "invitation"]},
    }
    RETRIEVAL_PATH.write_text(json.dumps({"weights": best_w}, indent=2), encoding="utf-8")
    metrics["retrieval"] = retrieval
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    progress(1.0, f"Reply retrieval tuned: {best_w}")
    return metrics
