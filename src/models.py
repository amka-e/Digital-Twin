"""Model training, comparison, selection and explainability.

Protocol (same for every target):
  1. One fixed, stratified train/test split (75/25, seed 42) shared by all targets,
     so a "held-out row" is unseen by every model.
  2. On the TRAIN part: stratified 5-fold CV over a small hyperparameter grid for
     each model family. Selection uses mean CV macro-F1.
  3. The selected model is refit on the full train part and scored once on TEST
     (accuracy, macro-F1, per-class precision/recall, confusion matrix).
No generative models are used anywhere: these are discriminative classifiers.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from .data import (CAT_FEATURES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, NUM_FEATURES, ROOT,
                   STYLE_MODEL_COL, TARGETS, TEXT_FEATURE)

SEED = 42
TEST_SIZE = 0.25
N_FOLDS = 5
MODELS_DIR = ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
BASELINE = "Baseline (majority)"


def text_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])


def text_only_preprocessor() -> ColumnTransformer:
    """TF-IDF of the incoming message only — used when no context is given, and for Message Type."""
    return ColumnTransformer([("text", text_features(), TEXT_FEATURE)], sparse_threshold=1.0)


def build_preprocessor() -> ColumnTransformer:
    text = text_features()
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3), CAT_FEATURES),
            # MinMax keeps every feature >= 0, which Complement NB requires.
            ("num", MinMaxScaler(clip=True), NUM_FEATURES),
            ("text", text, TEXT_FEATURE),
        ],
        sparse_threshold=1.0,
    )


def model_grid() -> dict[str, list[tuple[dict, object]]]:
    """Small, explicit grids so training stays fast enough for a live 'Retrain' button."""
    return {
        BASELINE: [({"strategy": "most_frequent"}, DummyClassifier(strategy="most_frequent"))],
        "Logistic Regression": [
            ({"C": c, "class_weight": "balanced"},
             LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=SEED))
            for c in (0.3, 1.0, 3.0, 10.0)
        ],
        "Linear SVM": [
            ({"C": c, "class_weight": "balanced"},
             LinearSVC(C=c, class_weight="balanced", random_state=SEED, max_iter=20000))
            for c in (0.03, 0.1, 0.3, 1.0)
        ],
        "Random Forest": [
            ({"n_estimators": 200, "min_samples_leaf": leaf, "class_weight": "balanced_subsample"},
             RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, class_weight="balanced_subsample",
                                    random_state=SEED, n_jobs=-1))
            for leaf in (1, 3)
        ],
        "Complement NB": [({"alpha": a}, ComplementNB(alpha=a)) for a in (0.1, 0.3, 1.0)],
        "Gradient Boosting": [
            ({"n_estimators": 150, "learning_rate": 0.1, "max_depth": 2, "subsample": 0.8, "max_features": "sqrt",
              "sample_weight": "balanced"},
             GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=2, subsample=0.8, max_features="sqrt",
                                        random_state=SEED)),
        ],
    }


def _needs_sample_weight(clf) -> bool:
    return isinstance(clf, GradientBoostingClassifier)


def _fit(clf, X, y):
    if _needs_sample_weight(clf):
        return clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return clf.fit(X, y)


def make_pipeline(clf) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


def fit_pipeline(pipe: Pipeline, X, y) -> Pipeline:
    if _needs_sample_weight(pipe.named_steps["clf"]):
        return pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    return pipe.fit(X, y)


def predict_proba_safe(pipe: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str], str]:
    """Class probabilities, or a softmax of decision scores for models without predict_proba."""
    classes = list(pipe.classes_)
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(X), classes, "probability"
        except AttributeError:
            pass
    scores = pipe.decision_function(X)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True), classes, "relative confidence (softmax of SVM scores)"


def split_indices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    strat = df["Decision"].astype(str) + "|" + df[STYLE_MODEL_COL].astype(str)
    if strat.value_counts().min() < 2:
        strat = df["Decision"]
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=strat)
    return np.sort(train_idx), np.sort(test_idx)


def _pretty_feature(name: str) -> str:
    if name.startswith("text__word__"):
        return f'word "{name.removeprefix("text__word__")}"'
    if name.startswith("text__char__"):
        return f'chars "{name.removeprefix("text__char__")}"'
    if name.startswith("cat__"):
        col_val = name.removeprefix("cat__")
        for col in CAT_FEATURES:
            if col_val.startswith(col + "_"):
                return f"{col} = {col_val[len(col) + 1:]}"
        return col_val
    if name.startswith("num__"):
        return name.removeprefix("num__")
    return name


def lr_top_features(pipe: Pipeline, k: int = 8) -> dict[str, list[dict]]:
    names = pipe.named_steps["prep"].get_feature_names_out()
    clf = pipe.named_steps["clf"]
    coefs = clf.coef_
    classes = list(clf.classes_)
    if coefs.shape[0] == 1:  # binary: one row of coefficients for classes[1]
        coefs = np.vstack([-coefs[0], coefs[0]])
    out = {}
    for ci, cls in enumerate(classes):
        order = np.argsort(coefs[ci])[::-1][:k]
        out[cls] = [{"feature": _pretty_feature(names[j]), "weight": round(float(coefs[ci, j]), 4)} for j in order]
    return out


def rf_permutation_importance(pipe: Pipeline, X_test, y_test) -> list[dict]:
    res = permutation_importance(pipe, X_test, y_test, scoring="f1_macro", n_repeats=5,
                                 random_state=SEED, n_jobs=1)
    rows = [{"feature": col, "mean": round(float(m), 4), "std": round(float(s), 4)}
            for col, m, s in zip(X_test.columns, res.importances_mean, res.importances_std)]
    return sorted(rows, key=lambda r: r["mean"], reverse=True)


def _per_class(y_true, y_pred, labels) -> list[dict]:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return [{"class": c, "precision": round(rep[c]["precision"], 3), "recall": round(rep[c]["recall"], 3),
             "f1": round(rep[c]["f1-score"], 3), "support": int(rep[c]["support"])} for c in labels]


def train_all(df: pd.DataFrame, data_path: Path | str = DEFAULT_DATA_PATH,
              progress: Callable[[float, str], None] | None = None) -> dict:
    """Train, compare and save models for every target. Returns the metrics dict."""
    np.random.seed(SEED)
    progress = progress or (lambda frac, msg: None)
    MODELS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    train_idx, test_idx = split_indices(df)
    X = df[FEATURE_COLUMNS]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    grid = model_grid()
    n_configs = sum(len(v) for v in grid.values())
    total_steps = len(TARGETS) * (N_FOLDS + 3)
    step = 0

    metrics = {
        "meta": {
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": SEED, "test_size": TEST_SIZE, "n_folds": N_FOLDS,
            "n_rows": int(len(df)), "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
            "train_ids": df["Id"].iloc[train_idx].astype(int).tolist(),
            "test_ids": df["Id"].iloc[test_idx].astype(int).tolist(),
            "data_path": str(Path(data_path).resolve().relative_to(ROOT)) if Path(data_path).resolve().is_relative_to(ROOT) else str(data_path),
            "sklearn_version": sklearn.__version__,
            "n_configs_per_target": n_configs,
        },
        "targets": {},
    }

    for key, spec in TARGETS.items():
        label = spec["label"]
        y = df[spec["column"]].astype(str)
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        classes = sorted(y.unique())

        # --- Stratified CV on train; preprocessing fit inside each fold (no leakage) ---
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        scores = {(fam, i): {"acc": [], "f1": []} for fam, cfgs in grid.items() for i in range(len(cfgs))}
        for fold, (tr, va) in enumerate(skf.split(X_train, y_train)):
            prep = build_preprocessor()
            Xtr = prep.fit_transform(X_train.iloc[tr])
            Xva = prep.transform(X_train.iloc[va])
            ytr, yva = y_train.iloc[tr], y_train.iloc[va]
            for fam, cfgs in grid.items():
                for i, (_, clf) in enumerate(cfgs):
                    model = _fit(clone(clf), Xtr, ytr)
                    pred = model.predict(Xva)
                    scores[(fam, i)]["acc"].append(accuracy_score(yva, pred))
                    scores[(fam, i)]["f1"].append(f1_score(yva, pred, average="macro", zero_division=0))
            step += 1
            progress(step / total_steps, f"{label}: CV fold {fold + 1}/{N_FOLDS}")

        families = []
        for fam, cfgs in grid.items():
            best_i = max(range(len(cfgs)), key=lambda i: np.mean(scores[(fam, i)]["f1"]))
            s = scores[(fam, best_i)]
            families.append({
                "model": fam, "params": cfgs[best_i][0],
                "cv_macro_f1": round(float(np.mean(s["f1"])), 4), "cv_macro_f1_std": round(float(np.std(s["f1"])), 4),
                "cv_accuracy": round(float(np.mean(s["acc"])), 4), "cv_accuracy_std": round(float(np.std(s["acc"])), 4),
                "grid_size": len(cfgs), "_idx": best_i,
            })

        # --- Refit each family's best config on train; score once on test ---
        fitted = {}
        for fam_row in families:
            pipe = fit_pipeline(make_pipeline(clone(grid[fam_row["model"]][fam_row["_idx"]][1])), X_train, y_train)
            pred = pipe.predict(X_test)
            fam_row["test_macro_f1"] = round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4)
            fam_row["test_accuracy"] = round(float(accuracy_score(y_test, pred)), 4)
            fitted[fam_row["model"]] = pipe
        step += 1
        progress(step / total_steps, f"{label}: refit + test evaluation")

        candidates = [f for f in families if f["model"] != BASELINE]
        best = max(candidates, key=lambda f: (f["cv_macro_f1"], f["cv_accuracy"]))
        best_pipe = fitted[best["model"]]
        test_pred = best_pipe.predict(X_test)
        baseline = next(f for f in families if f["model"] == BASELINE)
        joblib.dump(best_pipe, MODELS_DIR / f"{key}.joblib")

        # --- Explainability ---
        lr_pipe = fitted["Logistic Regression"]
        rf_pipe = fitted["Random Forest"]
        top = lr_top_features(lr_pipe)
        step += 1
        progress(step / total_steps, f"{label}: permutation importance (Random Forest)")
        perm = rf_permutation_importance(rf_pipe, X_test, y_test)
        step += 1
        progress(step / total_steps, f"{label}: done")

        for f in families:
            f.pop("_idx")
        metrics["targets"][key] = {
            "label": label, "column": spec["column"], "classes": classes,
            "class_counts": {c: int((y == c).sum()) for c in classes},
            "test_class_counts": {c: int((y_test == c).sum()) for c in classes},
            "families": families,
            "best_model": best["model"], "best_params": best["params"],
            "best_cv_macro_f1": best["cv_macro_f1"],
            "test": {
                "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
                "baseline_accuracy": baseline["test_accuracy"],
                "baseline_macro_f1": baseline["test_macro_f1"],
                "per_class": _per_class(y_test, test_pred, classes),
                "confusion_matrix": confusion_matrix(y_test, test_pred, labels=classes).tolist(),
            },
            "lr_top_features": top,
            "rf_permutation_importance": perm,
        }

    progress(0.97, "Message Type classifier")
    metrics["message_type"] = train_message_type(df, train_idx, test_idx)
    metrics["reaction"] = train_reaction(df)

    metrics["meta"]["train_seconds"] = round(time.time() - t0, 1)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    progress(1.0, f"Finished in {metrics['meta']['train_seconds']}s")
    return metrics


MESSAGE_TYPE_PATH = MODELS_DIR / "message_type.joblib"


def train_message_type(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray,
                       progress: Callable[[float, str], None] | None = None) -> dict:
    """Text-only Message Type classifier (LR vs Linear SVM vs majority baseline).

    Only types with at least MIN_TYPE_EXAMPLES labeled rows are learnable; rarer types are
    left to the rule labeler. Labels come from the rules (plus hand corrections), so until
    the review CSV is corrected this mostly measures how well the model mimics the rules.
    """
    from .message_type import CONFIDENCE_THRESHOLD, MESSAGE_TYPES, MIN_TYPE_EXAMPLES, predict_message_type

    progress = progress or (lambda f, m: None)
    y_all = df["Message Type"].astype(str)
    counts = y_all.value_counts()
    learnable = [t for t in MESSAGE_TYPES if counts.get(t, 0) >= MIN_TYPE_EXAMPLES]
    info = {"counts": {t: int(counts.get(t, 0)) for t in MESSAGE_TYPES}, "learnable": learnable,
            "min_examples": MIN_TYPE_EXAMPLES, "threshold": CONFIDENCE_THRESHOLD}
    if len(learnable) < 2:
        MESSAGE_TYPE_PATH.unlink(missing_ok=True)
        info["status"] = "rules only (fewer than 2 types have enough examples)"
        return info

    X = df[[TEXT_FEATURE]]
    tr = train_idx[y_all.iloc[train_idx].isin(learnable).to_numpy()]
    te = test_idx[y_all.iloc[test_idx].isin(learnable).to_numpy()]
    candidates = {BASELINE: DummyClassifier(strategy="most_frequent")}
    candidates.update({f"Logistic Regression (C={c})": LogisticRegression(C=c, class_weight="balanced",
                                                                           max_iter=5000, random_state=SEED)
                       for c in (1.0, 3.0, 10.0)})
    candidates.update({f"Linear SVM (C={c})": LinearSVC(C=c, class_weight="balanced", random_state=SEED,
                                                         max_iter=20000) for c in (0.1, 0.3, 1.0)})
    y_tr = y_all.iloc[tr]
    n_splits = int(min(N_FOLDS, y_tr.value_counts().min()))
    skf = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=SEED)
    rows = []
    for name, clf in candidates.items():
        f1s = []
        for a, b in skf.split(X.iloc[tr], y_tr):
            pipe = Pipeline([("prep", text_only_preprocessor()), ("clf", clone(clf))])
            pipe.fit(X.iloc[tr].iloc[a], y_tr.iloc[a])
            f1s.append(f1_score(y_tr.iloc[b], pipe.predict(X.iloc[tr].iloc[b]), average="macro", zero_division=0))
        rows.append({"model": name, "cv_macro_f1": round(float(np.mean(f1s)), 4),
                     "cv_macro_f1_std": round(float(np.std(f1s)), 4)})
    progress(0.5, "Message Type: CV done")
    best = max((r for r in rows if r["model"] != BASELINE), key=lambda r: r["cv_macro_f1"])
    pipe = Pipeline([("prep", text_only_preprocessor()), ("clf", clone(candidates[best["model"]]))])
    pipe.fit(X.iloc[tr], y_tr)
    base = Pipeline([("prep", text_only_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))])
    base.fit(X.iloc[tr], y_tr)
    pred = pipe.predict(X.iloc[te])
    y_te = y_all.iloc[te]
    joblib.dump(pipe, MESSAGE_TYPE_PATH)

    # End to end (classifier + rule fallback) against the labels on every test row
    routed = [predict_message_type(m, pipe) for m in df["Incoming Msg"].iloc[test_idx]]
    info.update({
        "status": "classifier + rule fallback",
        "families": rows, "best_model": best["model"], "best_cv_macro_f1": best["cv_macro_f1"],
        "test_macro_f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
        "test_baseline_macro_f1": round(float(f1_score(y_te, base.predict(X.iloc[te]), average="macro",
                                                       zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "test_classes": sorted(y_te.unique().tolist()),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=learnable).tolist(),
        "end_to_end_accuracy": round(float(np.mean([r.type == t for r, t in
                                                    zip(routed, y_all.iloc[test_idx])])), 4),
        "fallback_rate": round(float(np.mean([r.source == "rules" for r in routed])), 4),
        "n_test": int(len(test_idx)),
    })
    progress(1.0, "Message Type: done")
    return info


def load_message_type_model():
    return joblib.load(MESSAGE_TYPE_PATH) if MESSAGE_TYPE_PATH.exists() else None


TEXT_MODELS_DIR = MODELS_DIR / "text_only"
REACTION_PATH = MODELS_DIR / "reaction.joblib"


def train_reaction(df: pd.DataFrame) -> dict:
    """Train a text-only Reaction classifier only when real statement data allows it."""
    from .reaction import REACTION_MIN_ROWS, REACTIONS

    labeled = df[df["Reaction"].astype(str).isin(REACTIONS)] if "Reaction" in df else df.iloc[0:0]
    counts = labeled["Reaction"].value_counts() if len(labeled) else pd.Series(dtype=int)
    eligible = [r for r in REACTIONS if counts.get(r, 0) >= REACTION_MIN_ROWS]
    info = {"n_rows": int(len(labeled)), "counts": {r: int(counts.get(r, 0)) for r in REACTIONS},
            "min_rows": REACTION_MIN_ROWS, "eligible": eligible}
    if len(eligible) < 2:
        REACTION_PATH.unlink(missing_ok=True)
        info["status"] = (f"rules only — {len(labeled)} real statement rows; a class needs {REACTION_MIN_ROWS}+ "
                          "rows and at least 2 classes must qualify")
        return info
    data = labeled[labeled["Reaction"].isin(eligible)]
    X, y = data[[TEXT_FEATURE]], data["Reaction"].astype(str)
    pipe = Pipeline([("prep", text_only_preprocessor()),
                     ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=5000, random_state=SEED))])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    f1s = []
    for a, b in skf.split(X, y):
        m = clone(pipe).fit(X.iloc[a], y.iloc[a])
        f1s.append(f1_score(y.iloc[b], m.predict(X.iloc[b]), average="macro", zero_division=0))
    pipe.fit(X, y)
    joblib.dump(pipe, REACTION_PATH)
    info.update({"status": "classifier (rules for other classes / low confidence)",
                 "cv_macro_f1": round(float(np.mean(f1s)), 4), "cv_macro_f1_std": round(float(np.std(f1s)), 4)})
    return info


def load_text_models() -> dict[str, Pipeline]:
    return {key: joblib.load(TEXT_MODELS_DIR / f"{key}.joblib") for key in TARGETS
            if (TEXT_MODELS_DIR / f"{key}.joblib").exists()}


def load_reaction_model():
    return joblib.load(REACTION_PATH) if REACTION_PATH.exists() else None


def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_models() -> dict[str, Pipeline]:
    return {key: joblib.load(MODELS_DIR / f"{key}.joblib") for key in TARGETS
            if (MODELS_DIR / f"{key}.joblib").exists()}


def models_ready() -> bool:
    return METRICS_PATH.exists() and all((MODELS_DIR / f"{k}.joblib").exists() for k in TARGETS)
