"""Export slide-ready PNGs to presentation_assets/.

Usage:  python scripts/export_assets.py      (run scripts/train.py first)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CONTINUATION, STYLE_MODEL_COL, load_clean  # noqa: E402
from src.models import load_metrics  # noqa: E402
from src.ui import CLASS_COLORS, INDIGO, ROSE, AMBER, TEAL  # noqa: E402

OUT = ROOT / "presentation_assets"
INK, MUTED, GRID = "#1E2235", "#5B6178", "#E6E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def class_balance(df):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (col, title) in zip(axes, [("Decision", "Decision"), (STYLE_MODEL_COL, "Communication Style"),
                                       ("Response Length", "Response Length"), (CONTINUATION, "Continuation")]):
        counts = df[col].value_counts()
        bars = ax.bar(counts.index, counts.values, color=[CLASS_COLORS.get(c, INDIGO) for c in counts.index])
        ax.bar_label(bars, padding=2, color=INK)
        ax.set_title(title)
        ax.set_ylim(0, counts.max() * 1.18)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle(f"Class balance — {len(df)} messages", fontweight="bold", color=INK, y=1.04)
    save(fig, "class_balance.png")


def model_comparison(metrics):
    targets = list(metrics["targets"].values())
    fig, axes = plt.subplots(1, len(targets), figsize=(20, 4.6), sharex=True)
    fig.subplots_adjust(wspace=0.6)
    for ax, t in zip(axes, targets):
        fams = sorted(t["families"], key=lambda f: f["cv_macro_f1"])
        names = [f["model"].replace("Baseline (majority)", "Baseline") for f in fams]
        vals = [f["cv_macro_f1"] for f in fams]
        colors = [INDIGO if f["model"] == t["best_model"] else ("#CBD5E1" if f["model"].startswith("Baseline")
                                                                 else "#A5B4FC") for f in fams]
        ax.barh(names, vals, xerr=[f["cv_macro_f1_std"] for f in fams], color=colors,
                error_kw=dict(ecolor="#94A3B8", lw=1))
        ax.scatter([f["test_macro_f1"] for f in fams], names, marker="D", color=AMBER, zorder=3, s=28,
                   label="held-out test")
        base = next(f for f in fams if f["model"].startswith("Baseline"))["cv_macro_f1"]
        ax.axvline(base, color=ROSE, ls="--", lw=1.2)
        for y, v in enumerate(vals):
            ax.text(0.01, y, f"{v:.2f}", va="center", color="white" if v > 0.12 else INK, fontsize=9,
                    fontweight="bold")
        ax.set_title(t["label"])
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    fig.supxlabel("macro-F1 (bars = 5-fold CV mean ± sd, ◆ = held-out test, dashed = majority baseline)",
                  color=MUTED, fontsize=10)
    save(fig, "model_comparison.png")


def confusion_matrices(metrics):
    targets = list(metrics["targets"].values())
    fig, axes = plt.subplots(1, len(targets), figsize=(18, 4.4))
    for ax, t in zip(axes, targets):
        cm = np.array(t["test"]["confusion_matrix"])
        labels = t["classes"]
        ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#FFFFFF", "#C7D2FE", INDIGO]))
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                        color="white" if cm[i, j] > cm.max() * 0.6 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=20)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual (Sean)")
        ax.set_title(f"{t['label']}\n{t['best_model']} · macro-F1 {t['test']['macro_f1']:.2f}", fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "confusion_matrices.png")


def top_features(metrics):
    for key, t in metrics["targets"].items():
        classes = list(t["lr_top_features"])
        fig, axes = plt.subplots(1, len(classes), figsize=(4.6 * len(classes), 3.6))
        axes = np.atleast_1d(axes)
        for ax, cls in zip(axes, classes):
            rows = t["lr_top_features"][cls][:8][::-1]
            ax.barh([r["feature"] for r in rows], [r["weight"] for r in rows], color=CLASS_COLORS.get(cls, INDIGO))
            ax.set_title(cls)
            ax.grid(axis="x", color=GRID)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=9)
        fig.suptitle(f"{t['label']} — strongest logistic-regression features per class", fontweight="bold",
                     color=INK, y=1.04)
        fig.tight_layout()
        save(fig, f"top_features_{key}.png")


def pipeline_diagram():
    steps = [("Incoming message\n+ context", "relationship, invite type,\nhype, importance, cost,\ntime, status"),
             ("Features", "one-hot categories\nscaled numbers\nTF-IDF words + chars"),
             ("Classifiers", "Decision · Style\nLength · Continuation\n(best of 5 families)"),
             ("Retrieval", "Sean's real replies with\npredicted Decision,\nsame relationship group,\ncosine similarity"),
             ("Twin's reply", "top match\n+ 2 alternatives\nwith scores")]
    fig, ax = plt.subplots(figsize=(16, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    w, gap = 17, 3.75
    for i, (title, body) in enumerate(steps):
        x = i * (w + gap) + 0.5
        color = INDIGO if i in (2, 3) else TEAL if i == 4 else "#64748B"
        ax.add_patch(FancyBboxPatch((x, 2), w, 24, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc="#F7F7FC", ec=color, lw=2))
        ax.text(x + w / 2, 21.5, title, ha="center", va="center", fontsize=12.5, fontweight="bold", color=color)
        ax.text(x + w / 2, 11, body, ha="center", va="center", fontsize=10, color=INK, linespacing=1.4)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.5, 14), (x + w + gap - 0.5, 14), arrowstyle="-|>",
                                         mutation_scale=18, color="#A5A9C0", lw=2))
    ax.text(50, -1.5, "Analytical AI makes every decision; GenAI (optional) only words the reply and is checked afterwards.",
            ha="center", fontsize=10.5, color=MUTED, style="italic")
    save(fig, "pipeline_diagram.png")


def reply_quality(metrics):
    ret = metrics.get("retrieval")
    if not ret:
        return
    names = {"random": "Random reply", "v1": "v1: group + message sim", "tuned": "v2: tuned hybrid ranking"}
    colors = {"random": "#CBD5E1", "v1": "#64748B", "tuned": INDIGO}
    measures = [("reply_similarity", "Reply text similarity"), ("style_match", "Same style"),
                ("length_match", "Same length")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(measures))
    for n, k in enumerate(("random", "v1", "tuned")):
        vals = [ret["test"][k][m] for m, _ in measures]
        bars = ax.bar(x + (n - 1) * 0.27, vals, 0.27, color=colors[k], label=names[k])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9, color=INK)
    ax.set_xticks(x, [lbl for _, lbl in measures])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title(f"Does the twin answer like Sean? (held-out messages, n={ret['n_test']})")
    save(fig, "reply_quality.png")


def main():
    OUT.mkdir(exist_ok=True)
    metrics = load_metrics()
    if metrics is None:
        sys.exit("No models/metrics.json — run `python scripts/train.py` first.")
    df = load_clean().df
    class_balance(df)
    model_comparison(metrics)
    confusion_matrices(metrics)
    top_features(metrics)
    pipeline_diagram()
    reply_quality(metrics)


if __name__ == "__main__":
    main()
