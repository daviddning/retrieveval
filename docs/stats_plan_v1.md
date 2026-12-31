# Stats plan v1 — pre-registered

Registered before any inferential statistic was computed on the per-question
data. Aggregate arm rates were already published (README, project-log §13);
no pairwise significance test or confidence interval has been run on the
per-question rows as of this commit.

- Data: `results/per_question_v1.jsonl`
  (sha256 `d79f85075698cd962488bd503bb7d7dab36f837fed3a84acaa5a6bdfca0407e6`)
- Fixed seed 88, alpha 0.05, 10,000 paired percentile bootstrap resamples.
- Decision rule: a hypothesis is supported only if its Holm-adjusted exact
  p < 0.05 AND its bootstrap CI excludes 0.

## H1 (primary): hybrid-5 vs scan-1m

Paired on the shared scored questions (answerable + multi_hop).
Expectation carried from the v2.2 protocol: retrieval (hybrid top-5) is at
least as accurate as the whole-corpus scan at a fraction of the tokens.
Tests are two-sided regardless; delta = accuracy(hybrid-5) - accuracy(scan-1m).
Methods: paired bootstrap CI + exact McNemar on discordant pairs.

## H2 (secondary): hybrid-k200 vs random-128k

Paired on the shared scored questions of the ~128K selection pair.
Expectation: smart selection beats a random slice at a near-matched token
budget. Same methods, same two-sided treatment.

## Family and correction

Holm-Bonferroni over {H1, H2}. All other comparisons (k50, oracle arms,
random-1m, the four v1 systems) remain descriptive: rates and token counts
only, no p-values, no CIs.

## Judge panel (registered alongside)

Second judge: `z-ai/glm-5.3:free` via OpenRouter, grading with the identical
prompt (`retrieveval.generation.judge.build_judge_messages`), serial calls.

- Part 1: all 20 hand-labelled rows in `eval/judge_validation.jsonl`,
  passages re-derived deterministically with BM25 top-5 (same procedure as
  `scripts/validate_judge.py`).
- Part 2: seed-88 stratified sample of up to 15 non-mechanical judged rows
  per arm from {hybrid-5, scan-1m, hybrid-k200, random-128k}; the study's own
  deepseek verdict is the comparison target. Mechanical (verbatim-refusal)
  rows are excluded because no primary judge call exists for them.

Reported: agreement rates and Cohen's kappa. No pass/fail gate; a kappa
below 0.6 would be flagged in the README limitations as a caveat, not a
failure.

## Interpretation discipline

- The 50-question rungs stay suggestive regardless of p-values (small n).
- H1/H2 are reported either way; the plan does not depend on the direction
  of the outcome.

## Amendment (2026-12-30, pre-run)

The registered second-judge route `z-ai/glm-5.3:free` returned upstream 429s
(shared provider pool saturated — the same condition documented in
project-log §13 v2.3) on a single smoke call. The panel instead runs on the
paid `z-ai/glm-5.3-flash` via OpenRouter: same GLM-5.3 family, $0.075/M
input, $0.25/M output (live OpenRouter model listing, 2026-12-30), estimated
under $0.05 for the full panel. Everything else in the registration is
unchanged. No panel result had been seen when this amendment was committed.
