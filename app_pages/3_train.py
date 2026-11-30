import json

import pandas as pd
import streamlit as st

from src.data import ROOT
from src.models import N_FOLDS, SEED, TEST_SIZE, model_grid, train_all
from src.reply_eval import tune_and_evaluate
from src.report import write_results_md
from src.ui import active_data_path, get_data, get_metrics, header

header("Page 3", "Train models",
       "Retrain every classifier from scratch on the active dataset. Seeds are fixed, so results are reproducible.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Random seed", SEED)
c2.metric("Held-out test split", f"{TEST_SIZE:.0%}")
c3.metric("Cross-validation", f"Stratified {N_FOLDS}-fold")
c4.metric("Configs tried per target", sum(len(v) for v in model_grid().values()))

with st.expander("Search space (hyperparameter grid)"):
    rows = [{"Model": fam, "Configs": len(cfgs), "Values tried": "; ".join(json.dumps(p) for p, _ in cfgs)}
            for fam, cfgs in model_grid().items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Imbalance handling: class_weight='balanced' for LR, SVM and RF; balanced sample weights for "
               "Gradient Boosting; Complement NB is designed for skewed classes.")
    st.caption("Each target gets two models from this grid: text + context (trained with context dropout — "
               "every row duplicated with each context field hidden 40% of the time, training folds only) and "
               "text only. Plus a Message Type classifier and, once real statement data exists, a Reaction "
               "classifier. Takes about 1–2 minutes.")

df, _ = get_data()
path = active_data_path()

if st.button("Retrain all models", type="primary", icon=":material/refresh:"):
    bar = st.progress(0.0, text="Starting…")
    with st.status("Training 4 targets × 6 model families…", expanded=False) as status:
        def progress(frac, msg):
            bar.progress(min(frac, 1.0), text=msg)
            status.write(msg)
        metrics = train_all(df, data_path=path, progress=lambda f, m: progress(f * 0.92, m))
        metrics = tune_and_evaluate(df, metrics, progress=lambda f, m: progress(0.92 + 0.08 * f, m))
        write_results_md(metrics)
        status.update(label=f"Done in {metrics['meta']['train_seconds']} s", state="complete")
    st.cache_data.clear()
    st.cache_resource.clear()
    st.success("Models saved to `models/` and RESULTS.md refreshed. See the **Results** page.")

metrics = get_metrics()
if metrics:
    m = metrics["meta"]
    st.subheader("Chosen model per target")
    st.caption(f"Last trained {m['trained_at']} UTC on `{m['data_path']}` · {m['n_train']} train / {m['n_test']} test rows · "
               f"{m['train_seconds']} s")
    rows = []
    for t in metrics["targets"].values():
        best = next(f for f in t["families"] if f["model"] == t["best_model"])
        rows.append({"Target": t["label"], "Best model": t["best_model"],
                     "Hyperparameters": ", ".join(f"{k}={v}" for k, v in t["best_params"].items()),
                     "CV macro-F1": f"{best['cv_macro_f1']:.3f} ± {best['cv_macro_f1_std']:.3f}",
                     "Test macro-F1": round(t["test"]["macro_f1"], 3),
                     "Baseline macro-F1": round(t["test"]["baseline_macro_f1"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Best hyperparameters for every family"):
        for t in metrics["targets"].values():
            st.markdown(f"**{t['label']}**")
            st.dataframe(pd.DataFrame([{"Model": f["model"], "Params": json.dumps(f["params"]),
                                        "CV macro-F1": f["cv_macro_f1"], "CV accuracy": f["cv_accuracy"]}
                                       for f in t["families"]]), hide_index=True, width="stretch")
else:
    st.info("No models trained yet — click the button above.")
