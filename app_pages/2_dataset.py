from pathlib import Path

import streamlit as st

from src.data import CONTINUATION, DEFAULT_DATA_PATH, ROOT, STYLE_MODEL_COL, clean, load_raw, validate_columns
from src.ui import active_data_path, class_balance_fig, get_data, header

header("Page 2", "Dataset", "290 real message → reply pairs from Sean, labeled with context and response behaviour.")

df, log = get_data()
path = active_data_path()
is_default = path.resolve() == DEFAULT_DATA_PATH.resolve()
st.caption(f"Active file: `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name}` · "
           f"{len(df)} rows · {'default dataset' if is_default else 'uploaded dataset'}")

tab_table, tab_balance, tab_types, tab_log, tab_upload = st.tabs(
    ["Browse", "Class balance", "Message types", "Cleaning log", "Replace dataset"])

with tab_table:
    f1, f2, f3, f4 = st.columns(4)
    rel = f1.multiselect("Relationship", sorted(df["Relationship"].unique()))
    dec = f2.multiselect("Decision", sorted(df["Decision"].unique()))
    inv = f3.multiselect("Invitation Type", sorted(df["Invitation Type"].unique()))
    q = f4.text_input("Search messages", placeholder="e.g. badminton")
    view = df
    if rel:
        view = view[view["Relationship"].isin(rel)]
    if dec:
        view = view[view["Decision"].isin(dec)]
    if inv:
        view = view[view["Invitation Type"].isin(inv)]
    if q:
        mask = view["Incoming Msg"].str.contains(q, case=False, na=False) | \
               view["Actual Res Msg"].str.contains(q, case=False, na=False)
        view = view[mask]
    cols = ["Id", "Relationship", "Invitation Type", "Event Hype", "Importance", "Event Size", "Estimated Cost",
            "Time", "Status", "Context", "Incoming Msg", "Decision", "Communication Style", "Response Length",
            CONTINUATION, "Actual Res Msg"]
    st.caption(f"{len(view)} of {len(df)} rows")
    st.dataframe(view[cols], hide_index=True, width="stretch", height=430,
                 column_config={"Incoming Msg": st.column_config.TextColumn(width="large"),
                                "Actual Res Msg": st.column_config.TextColumn("Sean's reply", width="large"),
                                "Estimated Cost": st.column_config.NumberColumn(format="$%.0f")})

with tab_balance:
    st.markdown("Most targets are **heavily imbalanced** — a model that always guesses the majority class "
                "already looks accurate, which is why we report **macro-F1** and compare against that baseline.")
    a, b = st.columns(2)
    a.plotly_chart(class_balance_fig(df["Decision"], "Decision"), width="stretch")
    b.plotly_chart(class_balance_fig(df[STYLE_MODEL_COL], "Communication Style (merged for modeling)"),
                   width="stretch")
    a.plotly_chart(class_balance_fig(df["Response Length"], "Response Length"), width="stretch")
    b.plotly_chart(class_balance_fig(df[CONTINUATION], "Conversation Continuation"), width="stretch")
    st.plotly_chart(class_balance_fig(df["Relationship"], "Who is messaging (Relationship)"), width="stretch")

with tab_log:
    st.markdown("Every change made by `src/data.py`, in order. The original labels are kept; merged classes "
                "are stored in a separate modeling column.")
    st.dataframe(log, hide_index=True, width="stretch")
    st.markdown("**Original style labels → modeling labels**")
    st.dataframe(df.groupby(["Communication Style", STYLE_MODEL_COL]).size().rename("rows").reset_index(),
                 hide_index=True)
    st.caption("Gender is kept in the table but deliberately **not** used as a model feature.")

with tab_types:
    from src.message_type import MESSAGE_TYPES, REVIEW_PATH, label_dataset

    lab = label_dataset(df[df["Id"] < 10000])
    counts = df["Message Type"].value_counts().reindex(MESSAGE_TYPES, fill_value=0)
    a, b = st.columns([1, 1.4])
    a.plotly_chart(class_balance_fig(df["Message Type"], "Message Type (rules + hand corrections)"),
                   width="stretch")
    with b:
        st.markdown(
            "Every message is labeled by transparent rules (question marks, wh-words, invite phrases like "
            "*wanna / come / let's / can you*, emotion words, emojis). The dataset is almost entirely invitations "
            "and requests — **statements, banter and greetings barely appear**, which is why the twin treats them "
            "with rules and low-confidence replies until real examples are added.")
        st.dataframe(counts.rename("rows").reset_index().rename(columns={"index": "Message Type"}),
                     hide_index=True, width="stretch")
        st.download_button("Download labels for hand-correction (CSV)",
                           lab[["Id", "Invitation Type", "Incoming Msg", "Rule Type", "Rule Cues",
                                "Corrected Type"]].to_csv(index=False).encode("utf-8"),
                           file_name=REVIEW_PATH.name, mime="text/csv", icon=":material/download:")
        st.caption(f"Fill in 'Corrected Type' with one of: {', '.join(MESSAGE_TYPES)}. Save it as "
                   f"data/{REVIEW_PATH.name} and retrain; corrections override the rules.")
    st.dataframe(lab[["Id", "Incoming Msg", "Rule Type", "Rule Cues", "Corrected Type"]], hide_index=True,
                 width="stretch", height=320)

with tab_upload:
    st.markdown("Upload an updated `.xlsx` / `.csv` with the same 17 columns. It is validated and cleaned "
                "with the same rules, then becomes the active dataset for this session. "
                "Retrain on the **Train models** page to use it.")
    up = st.file_uploader("Replacement dataset", type=["xlsx", "csv"])
    if up is not None:
        try:
            raw = load_raw(up)
            missing = validate_columns(raw)
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                preview = clean(raw)
                st.success(f"Looks good: {len(preview.df)} rows after cleaning.")
                if st.button("Use this dataset", type="primary"):
                    dest = ROOT / "data" / f"uploaded_dataset{Path(up.name).suffix.lower()}"
                    dest.write_bytes(up.getvalue())
                    st.session_state["data_path"] = str(dest)
                    st.rerun()
        except Exception as exc:  # noqa: BLE001 - show any read error to the user
            st.error(f"Could not read that file: {exc}")
    if not is_default and st.button("Reset to the default dataset"):
        st.session_state.pop("data_path", None)
        st.rerun()
