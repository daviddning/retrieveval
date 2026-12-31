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

## Audit (human) — pending

    uv run python scripts/audit_questions.py            # keep / fix / skip, resumable
    uv run python scripts/audit_questions.py --apply    # writes eval/questions_issues.jsonl

`--apply` refuses while any question is unaudited.

## Freeze — pending, after the audit

1. `uv run python scripts/validate_questions.py eval/questions_issues.jsonl --corpus issues`
2. blind re-answer pass (v1 protocol step 4): re-answer every question from
   its gold chunk(s) alone and compare against the gold answer (API spend).
3. sha256 of the frozen file recorded in `eval/README.md` + a gate test
   asserting it (same pattern as v1).
4. No edits after the first tuning run; changes are a new version file.

## Experiment

`uv run python scripts/launch_corpus2.py` — idempotent; runs only after the
freeze. Stages: retrieval benchmark (4 systems, free) -> answer + judge the
4 systems -> whole-corpus scan -> summaries -> interaction table.
