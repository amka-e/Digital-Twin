import pandas as pd
import streamlit as st

from src.ui import (CLASS_COLORS, INDIGO, comparison_fig, confusion_fig, get_metrics, header, perm_fig,
                    weights_fig)

header("Page 4", "Results", "Every model against a majority-class baseline, for each of the four behaviours.")

metrics = get_metrics()
if not metrics:
    st.warning("Train the models first on the **Train models** page.")
    st.stop()

summary = []
for t in metrics["targets"].values():
    summary.append({"Target": t["label"], "Best model": t["best_model"],
                    "Test macro-F1": t["test"]["macro_f1"], "Baseline macro-F1": t["test"]["baseline_macro_f1"],
                    "Test accuracy": t["test"]["accuracy"], "Baseline accuracy": t["test"]["baseline_accuracy"]})
cols = st.columns(4)
for col, row in zip(cols, summary):
    lift = row["Test macro-F1"] - row["Baseline macro-F1"]
    col.metric(row["Target"], f"{row['Test macro-F1']:.2f} macro-F1", f"{lift:+.2f} vs baseline")

st.info(
    f"**Read these numbers honestly.** {metrics['meta']['n_rows']} messages from one person is a small dataset, and the "
    f"test split has only {metrics['meta']['n_test']} rows — rare classes (Long replies, Formal style, Delay) have just "
    "2–7 test examples, so a single prediction moves their scores a lot. Accuracy can look good while ignoring rare "
    "classes (e.g. always 'Short' = 82% accurate), so **macro-F1** — the unweighted average F1 over classes — is our "
    "main metric. Bars show 5-fold CV on the training part; diamonds show the one-time held-out test score.",
    icon=":material/info:")

tabs = st.tabs([t["label"] for t in metrics["targets"].values()])
for tab, (key, t) in zip(tabs, metrics["targets"].items()):
    with tab:
        a, b = st.columns([1.15, 1])
        a.plotly_chart(comparison_fig(t), width="stretch", key=f"cmp_{key}")
        b.plotly_chart(confusion_fig(t), width="stretch", key=f"cm_{key}")

        a, b = st.columns([1.15, 1])
        with a:
            st.markdown(f"**Per-class scores — {t['best_model']} on the test set**")
            st.dataframe(pd.DataFrame(t["test"]["per_class"]), hide_index=True, width="stretch")
            st.caption("Recall = of the times Sean actually did X, how often the twin predicted X. "
                       "Precision = when the twin predicted X, how often it was right.")
        with b:
            st.markdown("**All model families**")
            fam = pd.DataFrame(t["families"])[["model", "cv_macro_f1", "cv_macro_f1_std", "cv_accuracy",
                                                "test_macro_f1", "test_accuracy"]]
            st.dataframe(fam.sort_values("cv_macro_f1", ascending=False), hide_index=True, width="stretch")

        st.markdown("#### What drives the prediction")
        st.caption("Top positive logistic-regression weights per class (words, character chunks and context "
                   "values that push the model toward that class).")
        classes = list(t["lr_top_features"].keys())
        fcols = st.columns(len(classes))
        for col, cls in zip(fcols, classes):
            col.markdown(f"**{cls}**")
            col.plotly_chart(weights_fig(t["lr_top_features"][cls], CLASS_COLORS.get(cls, INDIGO)),
                             width="stretch", key=f"w_{key}_{cls}")
        st.plotly_chart(perm_fig(t["rf_permutation_importance"]), width="stretch", key=f"perm_{key}")
        st.caption("Permutation importance shuffles one input column at a time and measures how much test macro-F1 "
                   "drops. Near-zero or negative bars mean that column is not helping on this small test set.")

# ---------------- reply retrieval quality ----------------
st.divider()
st.subheader("Does the twin answer like Sean?")
ret = metrics.get("retrieval")
if not ret:
    st.info("Retrain the models to compute reply-retrieval scores.")
else:
    import plotly.graph_objects as go

    from src.ui import AMBER, SLATE, _style

    names = {"random": "Random reply (same pool)", "v1": "v1: group + message similarity",
             "tuned_no_type": "v2: tuned ranking, Decision-only pool", "tuned": "v3: tuned ranking + Message Type pool"}
    colors = {"random": "#CBD5E1", "v1": SLATE, "tuned_no_type": "#A5B4FC", "tuned": INDIGO}
    measures = [("reply_similarity", "Reply text similarity"), ("style_match", "Same style"),
                ("length_match", "Same length"), ("decision_match", "Same decision")]
    fig = go.Figure()
    for k in [k for k in names if k in ret["test"]]:
        vals = [ret["test"][k][m] for m, _ in measures]
        fig.add_bar(name=names[k], x=[lbl for _, lbl in measures], y=vals, marker_color=colors[k],
                    text=[f"{v:.2f}" for v in vals], textposition="outside", cliponaxis=False)
    fig = _style(fig, 340)
    fig.update_layout(barmode="group", showlegend=True, legend=dict(orientation="h", y=-0.15, x=0))
    fig.update_yaxes(range=[0, 1.05])
    a, b = st.columns([1.4, 1])
    a.plotly_chart(fig, width="stretch", key="retrieval_cmp")
    w = ret["weights"]
    b.markdown(
        f"Scored on the **{ret['n_test']} held-out rows**: for each, the twin retrieves a reply (never the row's "
        "own) and we compare it with what Sean actually wrote.\n\n"
        f"**v2 ranking** = {w['msg']:g}×message similarity + {w['context']:g}×context match + "
        f"{w['style']:g}×predicted style + {w['length']:g}×predicted length + {w['group']:g}×same group "
        f"− **{w['specific']:g}×too-specific details**. Weights were chosen from {ret['grid_size']} combinations "
        "on training rows only.\n\n"
        "The biggest gain comes from the *specificity* penalty: Sean mostly sends short, reusable replies "
        "(“Sure”, “Kk”, “Yeah ofc”), so a past reply full of details from another conversation "
        "(“my printer is running low on ink”) rarely sounds right.")
    st.caption("Reply text similarity is low for every method (Sean's real replies are short and varied), so read it "
               "relative to the random baseline. The decision match is the same for all three because they all use "
               "the predicted Decision.")
    with st.expander(f"Held-out messages where v1 and v2 picked different replies ({len(ret['examples'])})"):
        ex = pd.DataFrame(ret["examples"])[["incoming", "sean", "v1", "tuned", "v1_sim", "tuned_sim"]]
        ex.columns = ["Incoming", "Sean actually said", "v1 reply", "v2 reply", "v1 sim", "v2 sim"]
        st.dataframe(ex, hide_index=True, width="stretch")
    st.caption("v3 is what the app uses. The Message Type filter changes almost nothing on these held-out rows "
               "because nearly all of them are invitations or requests — it matters for statements, once real "
               "statement replies exist.")

# ---------------- text only vs text + context ----------------
st.divider()
st.subheader("Do we need context? Text only vs text + context")
cmp_rows = []
for key, t in metrics["targets"].items():
    cc = t.get("context_comparison")
    if not cc:
        continue
    for vname, vlabel in [("baseline", "Majority baseline"), ("text_only", "Text only"),
                          ("full_no_dropout", "Text + context (no dropout)"),
                          ("full_dropout", "Text + context + dropout (used)")]:
        r = cc[vname]
        cmp_rows.append({"Target": t["label"], "Model": vlabel, "CV macro-F1": r["cv_macro_f1"],
                         "CV sd": r.get("cv_macro_f1_std"), "Test macro-F1 (context given)": r["test_macro_f1"],
                         "Test macro-F1 (context hidden)": r["test_macro_f1_no_context"]})
if not cmp_rows:
    st.info("Retrain the models to compute this comparison.")
else:
    import plotly.graph_objects as go

    from src.ui import _style

    cmp = pd.DataFrame(cmp_rows)
    colors = {"Majority baseline": "#CBD5E1", "Text only": "#0D9488", "Text + context (no dropout)": "#A5B4FC",
              "Text + context + dropout (used)": INDIGO}
    a, b = st.columns(2)
    for col, measure, title in [(a, "CV macro-F1", "Stratified 5-fold CV (context given)"),
                                (b, "Test macro-F1 (context hidden)", "Held-out test, all context hidden")]:
        fig = go.Figure()
        for model, color in colors.items():
            sub = cmp[cmp["Model"] == model]
            fig.add_bar(name=model, x=sub["Target"], y=sub[measure], marker_color=color,
                        text=[f"{v:.2f}" for v in sub[measure]], textposition="outside", cliponaxis=False)
        fig = _style(fig, 360)
        fig.update_layout(barmode="group", title=title, showlegend=True, legend=dict(orientation="h", y=-0.2, x=0))
        fig.update_yaxes(range=[0, 1.05])
        col.plotly_chart(fig, width="stretch", key=f"ctx_{measure}")
    st.markdown(
        "- **When context is hidden**, a model trained only on full rows falls apart (often *below* the "
        "baseline) because it has never seen 'Unknown'. Context dropout fixes most of that, and the **text-only "
        "model** is the safest choice — so the twin switches to it when every context field is Unknown.\n"
        "- **When context is given**, compare the two 'Text + context' bars: that is the cost (or gain) of training "
        "with dropout. Small differences are within the CV spread (sd column below).")
    with st.expander("All numbers"):
        st.dataframe(cmp, hide_index=True, width="stretch")

# ---------------- message type + reaction ----------------
st.divider()
st.subheader("Message Type and Reaction")
mt = metrics.get("message_type")
if mt:
    a, b = st.columns([1, 1.3])
    with a:
        counts = pd.DataFrame({"Message Type": list(mt["counts"]), "rows": list(mt["counts"].values())})
        st.markdown("**Labeled rows per type** (rules + hand corrections)")
        st.dataframe(counts, hide_index=True, width="stretch")
    with b:
        if "families" in mt:
            st.markdown(f"**Classifier** — learns only types with ≥{mt['min_examples']} rows: "
                        f"{', '.join(mt['learnable'])}")
            st.dataframe(pd.DataFrame(mt["families"]), hide_index=True, width="stretch")
            st.markdown(
                f"Chosen: **{mt['best_model']}** · test macro-F1 **{mt['test_macro_f1']:.2f}** "
                f"(baseline {mt['test_baseline_macro_f1']:.2f}). With the rule fallback, "
                f"**{mt['end_to_end_accuracy']:.0%}** of the {mt['n_test']} test messages get their labeled type; "
                f"the rules decided **{mt['fallback_rate']:.0%}** of them.")
        else:
            st.markdown(f"**Classifier:** {mt['status']}")
    st.caption("Honest caveat: the labels come from the rule labeler (until someone hand-corrects "
               "data/message_types_for_review.csv), so these scores mostly measure how well the classifier "
               "imitates the rules. Types with almost no rows can only come from the rules.")
rx = metrics.get("reaction")
if rx:
    st.markdown(f"**Reaction:** {rx['status']}. Real statement rows per reaction: "
                + ", ".join(f"{k} {v}" for k, v in rx["counts"].items()))
