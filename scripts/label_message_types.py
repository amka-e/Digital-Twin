"""Label every dataset row with a Message Type and export a CSV for hand-correction.

Usage:  python scripts/label_message_types.py

Writes data/message_types_for_review.csv. To correct a label, type one of the seven
Message Types into the "Corrected Type" column and save; corrections are kept when this
script is re-run and override the rules everywhere (training, Dataset page).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_clean  # noqa: E402
from src.message_type import MESSAGE_TYPES, REVIEW_PATH, export_review_csv  # noqa: E402


def main() -> None:
    df = load_clean().df
    lab = export_review_csv(df)
    counts = lab["Message Type"].value_counts()
    print(f"Wrote {REVIEW_PATH.relative_to(ROOT)} ({len(lab)} rows, "
          f"{(lab['Corrected Type'] != '').sum()} hand-corrected)\n")
    print(f"{'Message Type':<22}{'rows':>6}")
    for t in MESSAGE_TYPES:
        print(f"{t:<22}{int(counts.get(t, 0)):>6}")


if __name__ == "__main__":
    main()
