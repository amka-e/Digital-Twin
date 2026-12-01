"""Hypothesis tests: GenAI alone vs GenAI guided by the analytical models.

H0: there is no difference between "GenAI alone" and "GenAI with analytical guidance".
H1: there is a difference (two-sided). Significance level alpha = 0.05.

For every held-out message both conditions wrote a reply; each reply was labeled with
Decision, Style, Length and Continuation, which we compare with Sean's real (gold) labels.

Tests (per run, and on both runs pooled):
  * Main — two-sample test of proportions (pooled two-proportion z-test) on the match rate
    for each label and for "all four labels match". Fisher's exact test as a small-sample check.
  * Word count — two-sample Welch t-test (and Mann-Whitney U) on the absolute difference between
    the reply's word count and Sean's real reply's word count.
  * Robustness — the two conditions answered the SAME messages, so the samples are paired.
    McNemar's exact test (proportions) and the Wilcoxon signed-rank test (word error) are the
    paired equivalents; Holm's correction adjusts for testing several labels at once.

Usage:  python scripts/hypothesis_tests.py [run1.json run2.json ...]
        (defaults to data/genai_eval/run*.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALPHA = 0.05
LABELS = ["decision", "style", "length", "continuation"]
CONDITIONS = ("alone", "guided")
OUT_MD = ROOT / "HYPOTHESIS_TESTS.md"
OUT_PNG = ROOT / "presentation_assets" / "genai_hypothesis_tests.png"


def words(text: str) -> int:
    return len(str(text).strip().strip('"').split())


def length_bucket(n_words: int) -> str:
    return "Short" if n_words <= 7 else "Medium" if n_words <= 14 else "Long"


def label_source_check(rows: list[dict]) -> dict:
    """How often each condition's reply labels equal the analytical prediction it was (or wasn't) given."""
    return {c: {lab: float(np.mean([r[c][lab] == r["analytical"][lab]["label"] for r in rows])) for lab in LABELS}
            for c in CONDITIONS}


def load(paths: list[Path]) -> dict[str, list[dict]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))["results"] for p in paths}


def outcomes(rows: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Per condition: 0/1 match arrays per label, 'all four', and absolute word-count error."""
    out = {}
    for c in CONDITIONS:
        o = {lab: np.array([r[c][lab] == r["gold"][lab] for r in rows], dtype=int) for lab in LABELS}
        o["all four"] = np.all([o[lab] for lab in LABELS], axis=0).astype(int)
        # Independent of the tool's labels: length bucket measured from the reply's own word count
        # (<= 7 words Short, <= 14 Medium; reproduces Sean's own length labels 96% of the time).
        o["length (measured)"] = np.array([length_bucket(r[c]["word_count"]) == r["gold"]["length"] for r in rows],
                                          dtype=int)
        o["word error"] = np.array([abs(r[c]["word_count"] - words(r["actual"])) for r in rows], dtype=float)
        out[c] = o
    return out


def two_proportion_z(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float, tuple[float, float]]:
    """Pooled two-proportion z-test (two-sided). Returns z, p, 95% Wald CI for p2 - p1."""
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se0 if se0 > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    return float(z), float(p), (p2 - p1 - zc * se, p2 - p1 + zc * se)


def mcnemar_exact(a: np.ndarray, g: np.ndarray) -> tuple[int, int, float]:
    """b = alone right & guided wrong, c = alone wrong & guided right; exact binomial p."""
    b = int(np.sum((a == 1) & (g == 0)))
    c = int(np.sum((a == 0) & (g == 1)))
    p = stats.binomtest(c, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def analyse(name: str, rows: list[dict]) -> dict:
    o = outcomes(rows)
    n = len(rows)
    props = []
    for m in LABELS + ["all four", "length (measured)"]:
        a, g = o["alone"][m], o["guided"][m]
        z, p, ci = two_proportion_z(int(a.sum()), n, int(g.sum()), n)
        fisher_p = stats.fisher_exact([[g.sum(), n - g.sum()], [a.sum(), n - a.sum()]])[1]
        b, c, mc_p = mcnemar_exact(a, g)
        props.append({"measure": m, "n": n, "alone": a.mean(), "guided": g.mean(), "diff": g.mean() - a.mean(),
                      "ci": ci, "z": z, "p": p, "fisher_p": float(fisher_p), "mcnemar_b": b, "mcnemar_c": c,
                      "mcnemar_p": mc_p})
    for row, adj in zip(props, holm([r["p"] for r in props])):
        row["p_holm"] = adj
    for row, adj in zip(props, holm([r["mcnemar_p"] for r in props])):
        row["mcnemar_p_holm"] = adj

    ea, eg = o["alone"]["word error"], o["guided"]["word error"]
    welch = stats.ttest_ind(eg, ea, equal_var=False)
    mw = stats.mannwhitneyu(eg, ea, alternative="two-sided")
    diffs = eg - ea
    wil = stats.wilcoxon(diffs) if np.any(diffs != 0) else None
    word = {"alone_mean": ea.mean(), "guided_mean": eg.mean(), "alone_sd": ea.std(ddof=1), "guided_sd": eg.std(ddof=1),
            "t": float(welch.statistic), "df": float(welch.df), "p": float(welch.pvalue),
            "mw_u": float(mw.statistic), "mw_p": float(mw.pvalue),
            "wilcoxon_p": float(wil.pvalue) if wil else 1.0, "n": n}
    return {"name": name, "n": n, "props": props, "word": word, "label_source": label_source_check(rows)}


def verdict(p: float) -> str:
    return "**reject H0**" if p < ALPHA else "fail to reject H0"


def to_markdown(results: list[dict], runs: dict[str, list[dict]]) -> str:
    lines = [
        "# Hypothesis tests — GenAI alone vs GenAI guided by the analytical models", "",
        "**H0:** there is no difference between GenAI alone and GenAI with analytical-model guidance.  ",
        "**H1:** there is a difference (two-sided).  **α = 0.05.**", "",
        f"Data: {len(runs)} evaluation runs ({', '.join(runs)}) of the same "
        f"{len(next(iter(runs.values())))} held-out messages, model "
        f"`{next(iter(runs.values()))[0]['model']}`. For each message both conditions wrote a reply; each reply's "
        "Decision, Style, Length and Continuation labels are compared with Sean's real labels (gold). "
        "A 'match rate' is the share of replies whose label equals Sean's.", "",
        "Main test: **two-sample z-test for proportions** (pooled), as requested. Because both conditions "
        "answered the *same* messages, the samples are really paired, so **McNemar's exact test** (paired) and "
        "**Holm's correction** for testing five measures at once are reported as robustness checks. "
        "The pooled analysis stacks both runs; the runs repeat the same messages, so its observations are not "
        "fully independent — treat it as supporting evidence, not the primary result.", "",
    ]
    for res in results:
        lines += [f"## {res['name']} (n = {res['n']} per condition)", "",
                  "| Measure | Alone | Guided | Diff (G − A) [95% CI] | z | p (2-sample) | p Holm | Verdict | "
                  "McNemar p (paired) | Fisher p |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["props"]:
            lines.append(
                f"| {r['measure'].title()} match | {r['alone']:.1%} | {r['guided']:.1%} | {r['diff']:+.1%} "
                f"[{r['ci'][0]:+.1%}, {r['ci'][1]:+.1%}] | {r['z']:.2f} | {r['p']:.4f} | {r['p_holm']:.4f} | "
                f"{verdict(r['p'])} | {r['mcnemar_p']:.4f} (b={r['mcnemar_b']}, c={r['mcnemar_c']}) | "
                f"{r['fisher_p']:.4f} |")
        w = res["word"]
        lines += ["", f"**Word-count error** (|reply words − Sean's words|): alone {w['alone_mean']:.2f} "
                      f"(sd {w['alone_sd']:.2f}) vs guided {w['guided_mean']:.2f} (sd {w['guided_sd']:.2f}). "
                      f"Welch t({w['df']:.1f}) = {w['t']:.2f}, p = {w['p']:.4f} → {verdict(w['p'])}. "
                      f"Mann-Whitney p = {w['mw_p']:.4f}; paired Wilcoxon p = {w['wilcoxon_p']:.4f}.", ""]
    ls = results[-1]["label_source"]
    lines += [
        "## Caveat: where the reply labels come from", "",
        "Share of replies whose label equals the analytical model's prediction:", "",
        "| Condition | Decision | Style | Length | Continuation |", "|---|---|---|---|---|",
        *[f"| {c} | " + " | ".join(f"{ls[c][lab]:.0%}" for lab in LABELS) + " |" for c in CONDITIONS], "",
        "The guided replies' Style and Continuation labels equal the prediction the model was given in 100% of "
        "cases — even when the reply text changed between runs, its labels did not. So the evaluation tool records "
        "the labels the guided GenAI was *told to follow*, not labels measured from the reply. For Style and "
        "Continuation (and largely Decision and Length) the guided match rate therefore measures the **analytical "
        "models' accuracy**, and the tests compare *who makes the better decision* (analytical model vs GenAI's own "
        "judgment) — not whether the guided reply text really has that style.", "",
        "Measures independent of those labels: **Length (measured)** — the word-count bucket of the actual reply "
        "text (≤7 words Short, ≤14 Medium; this rule reproduces Sean's own length labels 96% of the time) — and the "
        "**word-count error**. A text rule for continuation was also tried but was less accurate (79%) than always "
        "guessing 'No' (81%) on Sean's replies, so it is not used. Testing Style, Decision and Continuation of the "
        "reply text itself needs an independent rater (e.g. blind human ratings by teammates).", "",
        "## How to read this", "",
        "- *Reject H0* means the observed difference would be unlikely (p < 0.05) if guidance made no difference.",
        "- *Fail to reject H0* does **not** prove the two are the same — with ~55 messages the test can only "
        "detect fairly large differences.",
        "- McNemar's b/c: b = messages where only GenAI-alone matched Sean, c = where only the guided reply did. "
        "The paired test looks only at these disagreements, which makes it more sensitive than the 2-sample test.",
        "- The reply labels come from the evaluation tool's labeling of each generated reply; label noise affects "
        "both conditions equally.", "",
    ]
    return "\n".join(lines)


def chart(results: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = results[-1]
    measures = [r["measure"].title() for r in res["props"]]
    x = np.arange(len(measures))
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    for k, (c, color) in enumerate([("alone", "#94A3B8"), ("guided", "#4F46E5")]):
        vals = [r[c] for r in res["props"]]
        err = [1.96 * np.sqrt(v * (1 - v) / r["n"]) for v, r in zip(vals, res["props"])]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, yerr=err, capsize=3, color=color,
                      label="GenAI alone" if c == "alone" else "GenAI + analytical guidance",
                      error_kw=dict(ecolor="#475569", lw=1))
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], padding=2, fontsize=9)
    for i, r in enumerate(res["props"]):
        star = "significant" if r["p"] < ALPHA else "n.s."
        ptxt = "p<0.001" if r["p"] < 0.001 else f"p={r['p']:.3f}"
        ax.text(i, 1.06, f"{ptxt}\n{star}", ha="center", fontsize=8.5, color="#1E2235")
    ax.set_xticks(x, [m.replace(" (measured)", "\n(measured from text)") for m in measures])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Share of replies matching Sean")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", fontsize=9, ncol=2, bbox_to_anchor=(0.5, -0.16))
    ax.set_title(f"GenAI alone vs guided — {res['name']} (two-proportion z-test, α=0.05)", fontweight="bold")
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "data" / "genai_eval").glob("run*.json"))
    runs = load(paths)
    results = [analyse(name, rows) for name, rows in runs.items()]
    if len(runs) > 1:
        results.append(analyse("Both runs pooled", [r for rows in runs.values() for r in rows]))
    OUT_MD.write_text(to_markdown(results, runs), encoding="utf-8")
    chart(results)
    for res in results:
        print(f"\n== {res['name']} (n={res['n']} per condition)")
        print(f"{'measure':<14}{'alone':>8}{'guided':>8}{'diff':>8}{'z':>7}{'p':>9}{'p_holm':>9}{'McNemar p':>11}  verdict")
        for r in res["props"]:
            print(f"{r['measure']:<14}{r['alone']:>8.1%}{r['guided']:>8.1%}{r['diff']:>+8.1%}{r['z']:>7.2f}"
                  f"{r['p']:>9.4f}{r['p_holm']:>9.4f}{r['mcnemar_p']:>11.4f}  {verdict(r['p']).strip('*')}")
        w = res["word"]
        print(f"word error    {w['alone_mean']:>8.2f}{w['guided_mean']:>8.2f}   Welch t={w['t']:.2f} p={w['p']:.4f}  "
              f"MW p={w['mw_p']:.4f}  Wilcoxon p={w['wilcoxon_p']:.4f}")
    print(f"\nWrote {OUT_MD.relative_to(ROOT)} and {OUT_PNG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
