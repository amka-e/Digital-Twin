"""Data loading and cleaning for Text Twin Lab.

Everything that touches the raw spreadsheet lives here so that the app, the
training script and the asset exporter all see exactly the same cleaned data.
`clean()` returns both the cleaned frame and a human-readable cleaning log that
the Dataset page displays.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "Digital_Twin_Dataset_1.xlsx"
STATEMENTS_PATH = ROOT / "data" / "statements_template.csv"
DECISION_CLASSES = ["Accept", "Delay", "Reject"]

RAW_CONTINUATION = "Coversation Contuinuation"
CONTINUATION = "Conversation Continuation"

REQUIRED_COLUMNS = [
    "Id", "Gender", "Relationship", "Invitation Type", "Event Hype", "Importance",
    "Event Size", "Estimated Cost", "Time", "Status", "Context", "Incoming Msg",
    "Decision", "Communication Style", "Response Length", CONTINUATION, "Actual Res Msg",
]

ORDINAL_LEVELS = ["Low", "Medium", "Moderately High", "High", "Critically High"]

TYPO_FIXES = {
    "Event Hype": {"Meidum": "Medium"},
    "Importance": {"Critally High": "Critically High"},
    "Communication Style": {"Drect": "Direct"},
}

# Ultra-rare style classes are merged for modeling only; the original label is kept.
STYLE_MERGE = {"Playful": "Playful/Other", "Teasing": "Playful/Other", "Angry": "Playful/Other"}
STYLE_MODEL_COL = "Style (model)"

CAT_FEATURES = ["Relationship", "Invitation Type", "Time", "Status", "Context"]
NUM_FEATURES = ["log_event_size", "log_cost", "has_cost", "hype_ord", "importance_ord"]
TEXT_FEATURE = "Incoming Msg"
FEATURE_COLUMNS = CAT_FEATURES + NUM_FEATURES + [TEXT_FEATURE]

UNKNOWN = "Unknown"
# Everything on the Predict form except the message itself; all of these are optional.
CONTEXT_INPUTS = ["Relationship", "Invitation Type", "Event Hype", "Importance", "Event Size", "Estimated Cost",
                  "Time", "Status", "Context"]


UNKNOWN_TOKENS = {"", UNKNOWN, "Unknown / not needed", "nan", "None"}


def is_unknown(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return str(value).strip() in UNKNOWN_TOKENS


TARGETS = {
    "decision": {"label": "Decision", "column": "Decision"},
    "style": {"label": "Communication Style", "column": STYLE_MODEL_COL},
    "length": {"label": "Response Length", "column": "Response Length"},
    "continuation": {"label": "Conversation Continuation", "column": CONTINUATION},
}

RELATIONSHIP_GROUPS = {
    "Best Friend": "Inner circle",
    "Close Friend": "Inner circle",
    "Friend": "Friends",
    "New Friend": "Friends",
    "Girlfriend": "Romantic",
    "Romantic Interest": "Romantic",
    "Professor": "Professional",
}

_QUOTES = "\"'“”‘’"


@dataclass
class CleanResult:
    df: pd.DataFrame
    log: pd.DataFrame


def load_raw(source=None) -> pd.DataFrame:
    """Read the dataset from a path or an uploaded file-like object (xlsx or csv)."""
    source = source if source is not None else DEFAULT_DATA_PATH
    name = getattr(source, "name", str(source)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(source)
    return pd.read_excel(source)


def validate_columns(raw: pd.DataFrame) -> list[str]:
    """Return the required columns that are missing (accepting the misspelled continuation header)."""
    cols = {str(c).strip() for c in raw.columns}
    if RAW_CONTINUATION in cols:
        cols.add(CONTINUATION)
    return [c for c in REQUIRED_COLUMNS if c not in cols]


def strip_quotes(text: str) -> str:
    text = str(text).strip()
    while len(text) >= 2 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


def parse_cost(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    digits = re.sub(r"[^0-9.]", "", str(value))
    return float(digits) if digits else np.nan


def relationship_group(rel: str) -> str:
    return RELATIONSHIP_GROUPS.get(rel, "Other")


def _is_unknown_token(v) -> bool:
    return isinstance(v, str) and v.strip() in UNKNOWN_TOKENS


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model features. Works on the cleaned dataset and on single form inputs.

    A blank cost in the dataset means "no cost" (has_cost = 0). The string "Unknown" (from the
    form or from context-dropout augmentation) means "not given": those features become NaN and
    are filled by the model's imputer, which also adds a was-missing indicator.
    """
    out = df.copy()
    raw_cost = out["Estimated Cost"]
    unk_cost = raw_cost.map(_is_unknown_token).astype(bool)
    cost = pd.to_numeric(raw_cost.where(~unk_cost), errors="coerce")
    out["has_cost"] = cost.notna().astype(float)
    out["Estimated Cost"] = cost.fillna(0.0)
    out["log_cost"] = np.log1p(out["Estimated Cost"].clip(lower=0))
    out.loc[unk_cost, ["has_cost", "log_cost"]] = np.nan
    size = pd.to_numeric(out["Event Size"].where(~out["Event Size"].map(_is_unknown_token).astype(bool)),
                         errors="coerce")
    out["log_event_size"] = np.log1p(size.clip(lower=1))
    order = {lvl: float(i) for i, lvl in enumerate(ORDINAL_LEVELS)}
    out["hype_ord"] = out["Event Hype"].map(order)
    out["importance_ord"] = out["Importance"].map(order)
    return out


def clean(raw: pd.DataFrame) -> CleanResult:
    log: list[dict] = []

    def note(step, column, detail, rows):
        log.append({"Step": step, "Column": column, "What changed": detail, "Rows affected": int(rows)})

    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if RAW_CONTINUATION in df.columns:
        df = df.rename(columns={RAW_CONTINUATION: CONTINUATION})
        note("Rename column", CONTINUATION, f"'{RAW_CONTINUATION}' -> '{CONTINUATION}'", len(df))

    # 1. Whitespace
    for col in df.columns:
        if df[col].dtype == object:
            before = df[col].copy()
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            mask = before.fillna("") != df[col].fillna("")
            if mask.any():
                example = str(before[mask].iloc[0])
                example = example if len(example) <= 30 else example[:27] + "..."
                note("Strip whitespace", col, f"Removed leading/trailing spaces (e.g. '{example}')", mask.sum())

    # 2. Quotes around messages
    for col in ["Incoming Msg", "Actual Res Msg"]:
        before = df[col].astype(str)
        df[col] = before.map(strip_quotes)
        note("Strip quotes", col, "Removed surrounding quote marks from messages", (before != df[col]).sum())

    # 3. Typos
    for col, mapping in TYPO_FIXES.items():
        for wrong, right in mapping.items():
            n = (df[col] == wrong).sum()
            if n:
                df[col] = df[col].replace(wrong, right)
                note("Fix typo", col, f"'{wrong}' -> '{right}'", n)

    # 4. Cost
    raw_cost = df["Estimated Cost"]
    parsed = raw_cost.map(parse_cost)
    n_parsed = parsed.notna().sum()
    n_missing = parsed.isna().sum()
    df["Estimated Cost"] = parsed
    note("Parse cost", "Estimated Cost", "'$20' -> 20.0 (text to number)", n_parsed)
    note("Missing cost", "Estimated Cost", "Blank / NaN -> 0 and has_cost = 0 flag added", n_missing)

    # 5. Derived numeric features (ordinal encodings, logs)
    df = add_derived(df)
    note("Ordinal encode", "Event Hype, Importance",
         "Low=0 < Medium=1 < Moderately High=2 < High=3 < Critically High=4", len(df))
    big = (pd.to_numeric(df["Event Size"], errors="coerce") > 100).sum()
    note("Log transform", "Event Size, Estimated Cost",
         f"log(1+x) to tame outliers (max Event Size = {int(df['Event Size'].max())}; {big} rows > 100)", len(df))

    # 6. Rare class merge for modeling
    df[STYLE_MODEL_COL] = df["Communication Style"].replace(STYLE_MERGE)
    merged = df["Communication Style"].isin(["Teasing", "Angry"]).sum()
    note("Merge rare classes", STYLE_MODEL_COL,
         "Teasing + Angry merged into Playful -> 'Playful/Other' (modeling only; original kept)", merged)
    note("Rare feature values", "Categorical features",
         "Values seen < 3 times are pooled into an 'infrequent' bucket by the one-hot encoder", 0)

    for col in CAT_FEATURES + ["Event Hype", "Importance"]:
        df[col] = df[col].where(df[col].notna() & (df[col].astype(str).str.strip() != ""), UNKNOWN)
    df["Relationship Group"] = df["Relationship"].map(relationship_group)
    df["Id"] = pd.to_numeric(df["Id"], errors="coerce").astype(int)
    df = df.reset_index(drop=True)

    # 7. Message Type (rule labels, overridden by hand corrections in data/message_types_for_review.csv;
    #    rows from the statements file keep the type they were labeled with)
    from .message_type import label_dataset  # local import: message_type imports this module
    lab = label_dataset(df)
    given = df["Message Type"].fillna("").astype(str).str.strip() if "Message Type" in df else ""
    df["Message Type"] = np.where(given != "", given, lab["Message Type"].to_numpy())
    df["Reaction"] = df["Reaction"].fillna("").astype(str).str.strip() if "Reaction" in df else ""
    n_corr = int((lab["Corrected Type"] != "").sum())
    counts = ", ".join(f"{k} {v}" for k, v in df["Message Type"].value_counts().items())
    note("Message Type", "Message Type", f"Rule-based labels ({n_corr} hand-corrected): {counts}", len(df))
    return CleanResult(df=df, log=pd.DataFrame(log))


def load_statement_rows(path: Path = STATEMENTS_PATH) -> pd.DataFrame:
    """Real statement rows from the statements file (example rows and empty replies are skipped)."""
    if path is None or not Path(path).exists():
        return pd.DataFrame()
    st = pd.read_csv(path, dtype=str, keep_default_na=False)  # keep "N/A" as text
    reply = st["Actual Res Msg"].str.strip()
    real = st[(st["Example"].str.strip().str.lower() != "yes") & (reply != "") & ~reply.str.startswith("<")]
    return real.drop(columns=["Example"]).reset_index(drop=True)


def load_clean(source=None, statements_path: Path | None = STATEMENTS_PATH) -> CleanResult:
    raw = load_raw(source)
    st = load_statement_rows(statements_path)
    if len(st):
        raw = raw.rename(columns=lambda c: CONTINUATION if str(c).strip() == RAW_CONTINUATION else c)
        st = st.mask(st == "")
        st["Event Size"] = pd.to_numeric(st["Event Size"], errors="coerce")
        st["Id"] = pd.to_numeric(st["Id"], errors="coerce")
        raw = pd.concat([raw, st], ignore_index=True)
    res = clean(raw)
    if len(st):
        res.log.loc[len(res.log)] = {"Step": "Merge statements", "Column": "all",
                                     "What changed": f"Added {len(st)} real statement rows from {Path(statements_path).name}",
                                     "Rows affected": len(st)}
    else:
        res.log.loc[len(res.log)] = {"Step": "Merge statements", "Column": "all",
                                     "What changed": "No real statement rows yet in data/statements_template.csv "
                                                     "(only example rows)", "Rows affected": 0}
    return res


def make_input_frame(record: dict) -> pd.DataFrame:
    """Turn one form submission into a model-ready single-row frame. Any context field may be Unknown."""
    rec = dict(record)
    for c in CONTEXT_INPUTS:
        if is_unknown(rec.get(c)):
            rec[c] = UNKNOWN
    if rec["Estimated Cost"] != UNKNOWN and float(rec["Estimated Cost"]) == 0:
        rec["Estimated Cost"] = np.nan  # $0 on the form = no cost, like a blank cost in the dataset
    row = pd.DataFrame([rec])
    row["Incoming Msg"] = row["Incoming Msg"].map(strip_quotes)
    return add_derived(row)[FEATURE_COLUMNS]
