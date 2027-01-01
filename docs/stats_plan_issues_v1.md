# Stats plan — corpus 2 (issues): pre-registered

Registered before the corpus-2 experiment has run. No corpus-2 arm numbers
exist yet at the time of this commit.

- Data: `results/per_question_issues_v1.jsonl`, exported by
  `scripts/export_per_question.py --corpus issues` after the experiment
  (same row schema as the docs export).
- Fixed seed 88, alpha 0.05, 10,000 paired percentile bootstrap resamples,
  exact McNemar on discordant pairs, Holm-Bonferroni across the family.
- Decision rule: supported only if the Holm-adjusted exact p < 0.05 AND the
  bootstrap CI excludes 0. Tests are two-sided.

## H3 (primary): hybrid vs dense on the issues corpus

Paired on the shared scored questions (answerable + multi_hop).
Expectation: hybrid (RRF of BM25 + dense) >= dense-only — on the docs corpus
hybrid led dense by +12.5 correctness points; the open question is whether
messy issue-thread text narrows or reverses that. delta =
accuracy(issues-hybrid) - accuracy(issues-dense).

## H4 (secondary): hybrid vs whole-corpus scan on the issues corpus

Paired on the shared scored questions. Expectation carried from the docs
result (H1: accuracy within noise, ~29x the tokens per correct answer): the
test is whether the accuracy gap on issues is likewise within noise. delta =
accuracy(issues-hybrid) - accuracy(issues-scan-1m).

## Family and correction

Holm over {H3, H4}. Everything else (bm25, rerank, per-slice breakdowns,
token economics, the corpus x system interaction table) stays descriptive.

## Interaction table

`results/interaction_v1.json` (via `scripts/interaction_table.py`) is the
descriptive corpus x system table over the two tracked studies; no
inferential claim beyond H3/H4.
