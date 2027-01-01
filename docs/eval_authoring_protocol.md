# Eval authoring protocol — corpus 2 (Kubernetes issues)

The generate -> validate -> audit -> freeze pipeline, recorded with the fixed
parameters so the choice of source chunks and the checks are auditable. Rules
are the v1 rules from `eval/README.md`, applied to the issues corpus.

## Source snapshot

`data/manifests/k8s-issues-v1.json` pins it: 11,044 closed threads from
kubernetes/kubernetes, walked most-recently-updated first via GraphQL.
Filters: body >= 200 chars, >= 2 comments, no bot authors (bot comments are
dropped from the kept top-3 too). Content sha256 `e2e1e9bd...` — the chunker
refuses to run if the raw threads do not match.

Chunking (`retrieveval.ingest.issues_chunk`): title+body and per-comment
sections, any section over 600 words truncated to its first 600 (issue logs
carry the error in the head), consecutive sections packed into ~600-word
chunks (the breadcrumb line pushes ~8% of chunks slightly over, max 642 —
the same artifact the docs corpus has), ids `issues/<n>#<i>` — the docs Chunk
schema exactly.
Result: 12,866 chunks, ~8.7M tokens by the repo's chars/4 estimator. The docs
corpus is ~3.35M by the same estimator — this corpus is ~2.6x larger: chunk
granularity is matched (600-word chunks), total scale is not, and that is
stated rather than hidden.

## Sampling (recorded in `eval/sample_issues.json`, seed 20261230)

- answerable strata: body 60 + comment 30, plus reserves (10 + 6);
  one question per sampled chunk, stratum allocation stated up front.
- multi-hop pool: 120 body chunks from 120 distinct threads.
- traps: not drawn from the corpus (they are absence claims).

## Generation

Drafted by parallel subagents from the frozen sample: one question per chunk,
user's voice, no 5+ word copies except exact tokens, gold <= 2 sentences,
no yes/no, no compound asks for the answerable slice; multi-hop questions
need one fact from each of two different threads; traps carry an
`absence_check` with a corpus-verified 0-hit term (v1 trap schema).

Exception log: 3 comment chunks were unusable (triage/bot noise) and were
replaced from the reserve stratum (`issues/84730#1`, `issues/129080#1`,
`issues/139683#1` -> q088-q090); 3 reserves were themselves content-free and
stay unused. After a duplicate-term clash, q137 was re-drafted
(`terraform plan`, 0 corpus hits).

## Validation — `scripts/validate_questions.py eval/questions_issues_draft.jsonl --corpus issues`

- schema + slice counts 90/30/30: clean
- near-duplicate pairs (token Jaccard >= 0.7): none
- trap absence: all 30 terms re-verified against the corpus independently
  of the drafters — 0 hits each
- 5-gram leak flags: 2 remain, both documented exact-token exceptions
  (q045: the `k8s.io/kubernetes/pkg/apis/core/validation` package path the
  question asks about; q103: the quoted error string
  `Failed to update lock: net/http: request canceled`)
- BM25 leak pass (top-1 non-gold chunk reviewed for all 34 flags):
  30 near-miss, 2 add-gold applied (q021 += `issues/118791#0`;
  q040 += `issues/130042#0`), 0 wrong-gold

## Audit — done (2026-12-31, assistant-run, three loops)

Loop 1 (deterministic): `scripts/validate_questions.py` on the draft — clean
(schema 90/30/30, 0 duplicates, 0 absence violations, the 2 documented
exact-token leak exceptions only).

Loop 2 (blind verification): six verifier agents, 25 questions each, judging
strictly from the gold chunk text (answerable / gold_supported / matches;
traps: reads_normal / plausible). Result: 148 pass, 2 FAIL -> gold fixes:
q039 (the chunk attributes the trigger to Go commit eb7f515c4d, not "the
Kubernetes change") and q090 (overstated clause removed).

Loop 3 (blind re-answer pass): `scripts/reanswer_check.py` re-answers every
scored question from its gold chunk(s) alone and checks the reply against
the gold answer (`eval/reanswer_check_v1.jsonl`). First run: 117/120. The
three mismatches were fixed — q049 gold reworded to mirror the chunk title,
q060 question retargeted to the chunk's explicit statement, q005 question
retargeted to the stated fact with the gold aligned. Final: 120/120 match.

All decisions are recorded in `eval/issues_audit.jsonl` (keep/fix per id
with reviewer + reason); `scripts/audit_questions.py --apply` writes the
audited set.

## Freeze — done

- `eval/questions_issues.jsonl`: 150 items (90/30/30), sha256
  `ae1c9e9fc473e3ecb2b50f5cee1d192ac4f04e6c2016e439eb1cb60432b38c5b`
- recorded in `eval/README.md` (Frozen v2) and gated by
  `tests/test_issues_eval_gate.py` (sha, counts, trap absence_check)
- no edits after this point; changes are a new version file

## Experiment

`uv run python scripts/launch_corpus2.py` — idempotent; runs only after the
freeze. Stages: retrieval benchmark (4 systems, free) -> answer + judge the
4 systems -> whole-corpus scan -> summaries -> interaction table.
