# RetriEval

A retrieval + grounding evaluation harness over the Kubernetes documentation: a frozen
150-question benchmark, four retrieval systems, a grounded answerer + LLM judge, and a
CI gate that fails when quality drops.

## Headline — frozen eval v1 (90 answerable, 30 multi-hop, 30 traps)

| system          | recall@5 (answerable) | answer correct (120) | false-confidence (traps) |
|-----------------|----------------------:|---------------------:|-------------------------:|
| dense-only      | 0.756 | 0.825 | 0.067 |
| BM25-only       | 0.867 | 0.908 | 0.000 |
| hybrid (RRF)    | 0.878 | 0.950 | 0.067 |
| hybrid + rerank | 0.856 | 0.892 | 0.033 |

- eval set: 90 answerable (stratified sample), 30 unanswerable traps, 30 multi-hop.
  Frozen at `eval/questions.jsonl`, sha256 `34f18e37...`; labelling protocol in `eval/README.md`.
- answerer + judge: `deepseek-flash` (1M context) via the DeepSeek API; judge agreement 96.9%
  on 20 hand-labelled answers (v2 re-run: 97.5%). Per-model re-validation lives in `eval/`.
- corpus: pinned `kubernetes/website` snapshot-initial-v1.38 -> 5,198 chunks (~3.0M tokens).

## Long-context study (v2, 2026-12) — does "skip retrieval, stuff the prompt" work?

| strategy | correct | false-conf | tokens/question | tokens/correct |
|---|---|---|---:|---:|
| retrieval, hybrid top-5   | 0.942 | 0/30 | 7.1K   | 9.5K   |
| retrieval, hybrid top-50  | 1.000 | 0/25 | 60.5K  | 90.9K  |
| retrieval, hybrid top-200 | 0.980 | 0/25 | 103.1K | 157.9K |
| whole-corpus scan (no retrieval) | 0.925 | 0/30 | 206.7K | 279.5K |
| random ~128K slice | 0.060 | 0/25 | 124.5K | 3.1M |
| random ~1M slice   | 0.500 | 0/25 | 961.7K | 2.9M   |
| oracle: needle guaranteed in ~1M pile | 0.987 | — | 965.0K | 978.2K |

- Extraction survives the full 1M window: 0.987 with the needle at start/middle/end all
  near-perfect — no lost-in-the-middle. The advertised context is fully effective on real QA.
- "Skip search" is viable (0.925, never bluffs) but costs ~29x retrieval's tokens per correct
  answer; batching many questions per paste is what makes it economical at all.
- Selection intelligence is everything at small budgets: same ~125K budget — smart 0.98 vs
  random 0.06.
- Zero confident bluffs across 160 trap questions in 8 arms — honesty held at every pile size.
- Full protocol, pre-registrations, crash post-mortems, and conclusions: `docs/project-log.md` §13;
  data: `results/longcontext_v1.json`.

## Layout

    src/retrieveval/
      ingest/       fetch.py (pinned snapshot) · chunk.py (section-aware chunks)
      retrieval/    bm25 · dense (bge-small-en-v1.5 + FAISS) · hybrid (RRF) · rerank (cross-encoder)
      evaluation/   metrics (recall@k, MRR, nDCG@k) + benchmark CLI
      generation/   answerer · judge · CLI (incl. long-context arms: random / oracle / scan)
      longcontext.py  seeded piles, oracle placement, corpus partitioning, gold diagnostics
      analysis.py  per-arm aggregation: correctness, honesty, token economics, decomposition
      llm.py        OpenAI-compatible chat client (DeepSeek via urllib, no SDK)
    eval/           questions.jsonl · baselines/v1.json · README.md (protocol) · judge_validation*
    scripts/        launch_day1.py · launch_day2.py · validate_judge.py · analyze_longcontext.py
    tests/          CI gate: frozen eval hash · BM25 recall@5 · false-confidence (needs DEEPSEEK_API_KEY)
    results/        benchmark_v1.json · generation_v1.json · longcontext_v1.json

## Run it

    uv sync
    cp .env.example .env                                 # fill DEEPSEEK_API_KEY for generation
    uv run python -m retrieveval.ingest.fetch      # clones the pinned snapshot (needs git)
    uv run python -m retrieveval.ingest.chunk
    uv run python -m retrieveval.retrieval dense --build   # ~20 min CPU, cached in indexes/

    uv run python -m retrieveval.retrieval bm25 "which flag makes kubectl apply do a dry run"
    uv run python -m retrieveval.evaluation bm25           # dense | hybrid | rerank
    uv run python -m retrieveval.generation answer --system hybrid
    uv run python -m retrieveval.generation judge  --system hybrid
    uv run python -m retrieveval.generation report
    uv run python scripts/launch_day1.py                 # validation -> anchor -> oracle arms
    uv run python scripts/launch_day2.py                 # scan + matched 128K pair + analysis

    uv run pytest -q

## Status

Milestone 1: retrieval + generation measured on the frozen set; CI gate in place.
Milestone 2: long-context baseline + cost-accuracy frontier — done (see the v2 table above).
Not yet: other corpora (SEC/legal/API docs as config), agentic retrieval, MCP endpoint.
