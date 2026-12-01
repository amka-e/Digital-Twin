# Hypothesis tests — GenAI alone vs GenAI guided by the analytical models

**H0:** there is no difference between GenAI alone and GenAI with analytical-model guidance.  
**H1:** there is a difference (two-sided).  **α = 0.05.**

Data: 2 evaluation runs (run1, run2) of the same 55 held-out messages, model `gpt-4.1-mini-2025-04-14`. For each message both conditions wrote a reply; each reply's Decision, Style, Length and Continuation labels are compared with Sean's real labels (gold). A 'match rate' is the share of replies whose label equals Sean's.

Main test: **two-sample z-test for proportions** (pooled), as requested. Because both conditions answered the *same* messages, the samples are really paired, so **McNemar's exact test** (paired) and **Holm's correction** for testing five measures at once are reported as robustness checks. The pooled analysis stacks both runs; the runs repeat the same messages, so its observations are not fully independent — treat it as supporting evidence, not the primary result.

## run1 (n = 55 per condition)

| Measure | Alone | Guided | Diff (G − A) [95% CI] | z | p (2-sample) | p Holm | Verdict | McNemar p (paired) | Fisher p |
|---|---|---|---|---|---|---|---|---|---|
| Decision match | 81.8% | 85.5% | +3.6% [-10.2%, +17.4%] | 0.52 | 0.6062 | 1.0000 | fail to reject H0 | 0.7744 (b=5, c=7) | 0.7973 |
| Style match | 50.9% | 78.2% | +27.3% [+10.1%, +44.4%] | 2.99 | 0.0028 | 0.0112 | **reject H0** | 0.0041 (b=5, c=20) | 0.0049 |
| Length match | 85.5% | 83.6% | -1.8% [-15.3%, +11.7%] | -0.26 | 0.7920 | 1.0000 | fail to reject H0 | 1.0000 (b=6, c=5) | 1.0000 |
| Continuation match | 36.4% | 89.1% | +52.7% [+37.6%, +67.9%] | 5.72 | 0.0000 | 0.0000 | **reject H0** | 0.0000 (b=2, c=31) | 0.0000 |
| All Four match | 21.8% | 54.5% | +32.7% [+15.6%, +49.8%] | 3.53 | 0.0004 | 0.0021 | **reject H0** | 0.0005 (b=4, c=22) | 0.0008 |
| Length (Measured) match | 78.2% | 72.7% | -5.5% [-21.5%, +10.6%] | -0.66 | 0.5063 | 1.0000 | fail to reject H0 | 0.6291 (b=10, c=7) | 0.6582 |

**Word-count error** (|reply words − Sean's words|): alone 3.42 (sd 3.05) vs guided 2.93 (sd 2.65). Welch t(105.9) = -0.90, p = 0.3700 → fail to reject H0. Mann-Whitney p = 0.4202; paired Wilcoxon p = 0.1217.

## run2 (n = 55 per condition)

| Measure | Alone | Guided | Diff (G − A) [95% CI] | z | p (2-sample) | p Holm | Verdict | McNemar p (paired) | Fisher p |
|---|---|---|---|---|---|---|---|---|---|
| Decision match | 80.0% | 85.5% | +5.5% [-8.6%, +19.5%] | 0.76 | 0.4492 | 1.0000 | fail to reject H0 | 0.5811 (b=5, c=8) | 0.6148 |
| Style match | 50.9% | 78.2% | +27.3% [+10.1%, +44.4%] | 2.99 | 0.0028 | 0.0112 | **reject H0** | 0.0059 (b=6, c=21) | 0.0049 |
| Length match | 83.6% | 85.5% | +1.8% [-11.7%, +15.3%] | 0.26 | 0.7920 | 1.0000 | fail to reject H0 | 1.0000 (b=4, c=5) | 1.0000 |
| Continuation match | 36.4% | 89.1% | +52.7% [+37.6%, +67.9%] | 5.72 | 0.0000 | 0.0000 | **reject H0** | 0.0000 (b=3, c=32) | 0.0000 |
| All Four match | 23.6% | 54.5% | +30.9% [+13.6%, +48.2%] | 3.32 | 0.0009 | 0.0045 | **reject H0** | 0.0009 (b=4, c=21) | 0.0016 |
| Length (Measured) match | 74.5% | 76.4% | +1.8% [-14.3%, +17.9%] | 0.22 | 0.8247 | 1.0000 | fail to reject H0 | 1.0000 (b=8, c=9) | 1.0000 |

**Word-count error** (|reply words − Sean's words|): alone 3.36 (sd 2.98) vs guided 2.93 (sd 2.48). Welch t(104.5) = -0.83, p = 0.4060 → fail to reject H0. Mann-Whitney p = 0.5083; paired Wilcoxon p = 0.2593.

## Both runs pooled (n = 110 per condition)

| Measure | Alone | Guided | Diff (G − A) [95% CI] | z | p (2-sample) | p Holm | Verdict | McNemar p (paired) | Fisher p |
|---|---|---|---|---|---|---|---|---|---|
| Decision match | 80.9% | 85.5% | +4.5% [-5.3%, +14.4%] | 0.90 | 0.3674 | 1.0000 | fail to reject H0 | 0.4244 (b=10, c=15) | 0.4713 |
| Style match | 50.9% | 78.2% | +27.3% [+15.2%, +39.4%] | 4.23 | 0.0000 | 0.0001 | **reject H0** | 0.0000 (b=11, c=41) | 0.0000 |
| Length match | 84.5% | 84.5% | +0.0% [-9.6%, +9.6%] | 0.00 | 1.0000 | 1.0000 | fail to reject H0 | 1.0000 (b=10, c=10) | 1.0000 |
| Continuation match | 36.4% | 89.1% | +52.7% [+42.0%, +63.4%] | 8.09 | 0.0000 | 0.0000 | **reject H0** | 0.0000 (b=5, c=63) | 0.0000 |
| All Four match | 22.7% | 54.5% | +31.8% [+19.7%, +44.0%] | 4.85 | 0.0000 | 0.0000 | **reject H0** | 0.0000 (b=8, c=43) | 0.0000 |
| Length (Measured) match | 76.4% | 74.5% | -1.8% [-13.2%, +9.6%] | -0.31 | 0.7540 | 1.0000 | fail to reject H0 | 0.8642 (b=18, c=16) | 0.8756 |

**Word-count error** (|reply words − Sean's words|): alone 3.39 (sd 3.00) vs guided 2.93 (sd 2.55). Welch t(212.5) = -1.23, p = 0.2190 → fail to reject H0. Mann-Whitney p = 0.2934; paired Wilcoxon p = 0.0577.

## Caveat: where the reply labels come from

Share of replies whose label equals the analytical model's prediction:

| Condition | Decision | Style | Length | Continuation |
|---|---|---|---|---|
| alone | 75% | 51% | 79% | 38% |
| guided | 98% | 100% | 94% | 100% |

The guided replies' Style and Continuation labels equal the prediction the model was given in 100% of cases — even when the reply text changed between runs, its labels did not. So the evaluation tool records the labels the guided GenAI was *told to follow*, not labels measured from the reply. For Style and Continuation (and largely Decision and Length) the guided match rate therefore measures the **analytical models' accuracy**, and the tests compare *who makes the better decision* (analytical model vs GenAI's own judgment) — not whether the guided reply text really has that style.

Measures independent of those labels: **Length (measured)** — the word-count bucket of the actual reply text (≤7 words Short, ≤14 Medium; this rule reproduces Sean's own length labels 96% of the time) — and the **word-count error**. A text rule for continuation was also tried but was less accurate (79%) than always guessing 'No' (81%) on Sean's replies, so it is not used. Testing Style, Decision and Continuation of the reply text itself needs an independent rater (e.g. blind human ratings by teammates).

## How to read this

- *Reject H0* means the observed difference would be unlikely (p < 0.05) if guidance made no difference.
- *Fail to reject H0* does **not** prove the two are the same — with ~55 messages the test can only detect fairly large differences.
- McNemar's b/c: b = messages where only GenAI-alone matched Sean, c = where only the guided reply did. The paired test looks only at these disagreements, which makes it more sensitive than the 2-sample test.
- The reply labels come from the evaluation tool's labeling of each generated reply; label noise affects both conditions equally.
