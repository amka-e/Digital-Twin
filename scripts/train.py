"""Train all models from the command line and refresh RESULTS.md.

Usage:  python scripts/train.py [path/to/dataset.xlsx]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DEFAULT_DATA_PATH, load_clean  # noqa: E402
from src.models import train_all  # noqa: E402
from src.reply_eval import tune_and_evaluate  # noqa: E402
from src.report import write_results_md  # noqa: E402


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    df = load_clean(path).df
    metrics = train_all(df, data_path=path,
                        progress=lambda f, m: print(f"[{f:5.0%}] {m}", flush=True))
    metrics = tune_and_evaluate(df, metrics, progress=lambda f, m: print(f"[retrieval] {m}", flush=True))
    write_results_md(metrics)
    print()
    for t in metrics["targets"].values():
        print(f"{t['label']:<28} best={t['best_model']:<20} CV macro-F1={t['best_cv_macro_f1']:.3f}  "
              f"test macro-F1={t['test']['macro_f1']:.3f} (baseline {t['test']['baseline_macro_f1']:.3f})  "
              f"test acc={t['test']['accuracy']:.3f} (baseline {t['test']['baseline_accuracy']:.3f})")
    for name, r in metrics["retrieval"]["test"].items():
        print(f"Reply retrieval [{name:<6}] reply-sim={r['reply_similarity']:.3f}  style={r['style_match']:.2f}  "
              f"length={r['length_match']:.2f}")


if __name__ == "__main__":
    main()
