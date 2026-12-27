# RetriEval — next-session handover

**Updated:** 2026-12-27  
**Repo:** `https://github.com/daviddning/retrieveval`  
**Local checkout:** `C:\Users\david\retrieveval`  
**Branch/state before this handover:** `main`, clean at `c6df2ac`; upstream matched; latest GitHub Actions run passed. This handover is a new file and will be committed separately.  
**Run state:** the eight-arm study is complete. No active experiment process was found. Do not relaunch Day 1 or Day 2 by default.

## What RetriEval is

A retrieval-and-grounding evaluation harness over a pinned Kubernetes documentation corpus. The product is the frozen benchmark, the repeatable measurement pipeline, and the CI quality gate—not a trained model or a chatbot. The long-form method, decisions, protocol amendments, failure notes, and results are in [`project-log.md`](project-log.md), especially §13. The public overview is [`../README.md`](../README.md).

## Corpus and frozen benchmark

- Source: `kubernetes/website`, tag `snapshot-initial-v1.38`, commit `8f62d01ed2062adeb219eef5b0ae0494cb0ab9e5`.
- Processed corpus: 5,198 section-aware chunks in `data/processed/chunks.jsonl` (local, gitignored).
- Frozen eval: `eval/questions.jsonl`, 150 questions: 90 answerable, 30 multi-hop, 30 unanswerable traps. SHA256: `34f18e37f462a8115c24c8dcbafd4503c62efdffab8623f232fd6e7dd50da09f`.
- Four original retrieval systems remain measured: BM25, dense, RRF hybrid, and hybrid plus reranker. The frozen v1 baseline is in `eval/baselines/v1.json`.

## Completed work

### Milestone 1 — retrieval + grounded answering

Four retrievers were evaluated; a grounded answerer and LLM judge were added; the judge was checked against 20 hand-labelled answers; deterministic retrieval/frozen-set gates run in CI. The judge re-validation for the long-context study scored **0.975 agreement (39/40 rubric comparisons)**. Detailed original scores and methodology are in the README and project log.

### Milestone 2 — long-context / cost frontier

The study uses `deepseek-flash` through the DeepSeek API. All eight final arms have complete answer and judged files under local `runs/`; the aggregate is committed at [`../results/longcontext_v1.json`](../results/longcontext_v1.json).

| Arm | Scored questions | Correct | Key note |
|---|---:|---:|---|
| `hybrid-5` | 120 (+30 traps) | 113/120 (0.942) | 0/30 trap bluffs; ~7.1K prompt tokens/question |
| `oracle-5k` | 40 | 40/40 | Gold passage inserted; diagnostic control |
| `oracle-1m` | 75 | 74/75 (0.987) | Gold passage inserted; start 25/25, middle 24/25, end 25/25 |
| `scan-1m` | 120 (+30 traps) | 111/120 (0.925) | Four ordered corpus parts, map/reduce; 0/30 trap bluffs |
| `hybrid-k50` | 50 (+25 traps) | 50/50 | Subsampled rung; 0/25 trap bluffs |
| `hybrid-k200` | 50 (+25 traps) | 49/50 (0.980) | Subsampled rung; 0/25 trap bluffs |
| `random-128k` | 50 (+25 traps) | 3/50 (0.060) | 1 additional wrong answer, 46 refusals; 0/25 trap bluffs |
| `random-1m` | 50 (+25 traps) | 25/50 (0.500) | 25 refusals, no wrong answered items; 0/25 trap bluffs |

**Interpretation limits:** the scan is a practical no-retrieval map/reduce strategy, not one 3.35M-token prompt (that exceeds the model window). It scans four corpus-ordered parts; 30 questions are batched per map call, then candidate answers are reduced. One malformed batch fell back to per-question calls. The oracle arms use the answer key to place gold passages and are controls, not usable search systems. The 50-question rungs are suggestive, not enough to claim a universal top-k optimum. No paired bootstrap confidence intervals or significance tests have been run.

Saved usage shows **125.75M prompt-cache-hit tokens**, **72.69M cache-miss tokens**, and 50,916 output tokens across the logged arms. Cache-aware off-peak pricing estimates **$11.31 for logged arm calls only**. This excludes smoke/judge-validation calls and failed/partial attempts whose per-call usage was not saved, so it is not the exact total account charge. In `results/longcontext_v1.json`, `estimated_billed_usd_offpeak` is the cache-aware estimate; `reference_prompt_usd` prices all prompt tokens as misses and is only an all-miss reference.

## What went wrong—and what is already fixed

1. First `oracle-1m` attempt: the server closed a connection (`RemoteDisconnected`); the LLM client did not retry that network error. It now retries transient network failures and uses a 600-second timeout. The failed phase saved no per-item rows; any accepted-call cost from it cannot be reconstructed.
2. Second attempt: a prose-biased 600-chunk chars/token sample made the estimated 1M pile exceed the actual context limit. The provider rejected it at 1,074,607 requested tokens versus a 1,048,576-token limit. The budget estimator was restored to a conservative chars/4 and deterministic 4xx errors now fail fast. The later complete oracle run fit and finished.
3. Day 1 then finished all model calls but its report formatter crashed on a `None` trap rate for oracle arms. The formatter was fixed and analysis rerun from saved data.
4. Day 2 completed with exit code 0. One scan batch used the documented per-question fallback; all answer/judgment row counts match.
5. Final review corrected a cost-reporting mistake: caching did occur. Current README/project-log/results reflect the saved hit/miss usage and distinguish cache-aware estimated billing from all-miss reference pricing.

## Where files live / how to inspect without spending API credits

- Full protocol and chronological decisions: `docs/project-log.md` §13.
- Final aggregate, eight arms and token/cache-aware cost fields: `results/longcontext_v1.json`.
- Raw per-question outputs: `runs/answers_*.jsonl`, `runs/judged_*.jsonl`, and `runs/meta_scan-1m.json`. **These are local and gitignored**, so the public repo cannot independently recompute the per-question bootstrap yet.
- Judge validation: `eval/judge_validation_v2_summary.json` and `eval/judge_validation_v2.jsonl`.
- The paid key is in the gitignored `.env`; never copy its value into a handover, terminal output, commit, or chat.
- Safe offline checks:

  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run python -m pytest -q tests/test_metrics.py tests/test_retrieval_gate.py tests/test_longcontext.py tests/test_analysis.py
  ```

  **Do not run bare `uv run pytest -q` casually:** because `.env` contains `DEEPSEEK_API_KEY`, `tests/test_groundedness_gate.py` opts in and makes live API calls (about 60 calls).
- Offline report regeneration (reads local `runs/`; writes the aggregate):

  ```bash
  uv run python scripts/analyze_longcontext.py --arms hybrid-5,oracle-5k,oracle-1m,scan-1m,hybrid-k200,random-128k,hybrid-k50,random-1m
  ```

- `scripts/launch_day1.py` and `scripts/launch_day2.py` make paid model calls. They are idempotent for existing judged artifacts, but **do not run them to check status**.

## Recommended next steps

1. **Statistical close-out (recommended immediate next milestone):** export a compact, safe per-question table (question ID, slice, arm, verdict, refusal, tokens/cache usage; no full passage text) into a tracked results artifact, then compute paired bootstrap intervals for the full-size hybrid-5 vs scan-1m comparison and a slice/error analysis. This addresses the biggest limitation before making a broad claim.
2. **External validity:** add one second pinned corpus and its own frozen, hand-labelled eval; repeat only the most informative arms first. Do not jump to three new corpora at once.
3. **Agentic retrieval:** compare one-shot hybrid with query-decomposition/iterative search on the multi-hop slice at a declared budget.
4. **MCP productization:** after selecting a validated corpus/search configuration, expose search as an MCP tool for agents to call, returning cited chunks. MCP is the delivery interface; it does not itself evaluate users' private RAG systems.
5. Defer C++ BM25 and a FastAPI front end unless a specific systems-engineering goal makes them valuable; they are not needed to validate the study's main claim.

**Next session should begin by reading this handover and `docs/project-log.md` §13. No experiment is running or waiting to resume.**
