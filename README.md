# RetriEval

[![ci](https://github.com/daviddning/retrieveval/actions/workflows/ci.yml/badge.svg)](https://github.com/daviddning/retrieveval/actions/workflows/ci.yml)

**A retrieval + grounding evaluation harness over the Kubernetes documentation.**
Frozen question sets, four retrieval systems, a grounded answerer + LLM judge,
long-context and agentic baselines, an MCP server — and CI gates that fail when
the numbers move. Seven hypotheses, all pre-registered and committed before
their experiments ran: five supported, two reported as not supported.

Stack is deliberately boring: own metrics and own statistics (exact McNemar,
paired bootstrap, Holm — pure Python, no scipy), no eval framework. The
interesting parts are methodological: every question set, statistical plan and
ablation design is frozen and sha-pinned *before* the run, every published
statistic is recomputed from the tracked per-question export by a test, and
negative results stay in the text.

## What the numbers say

- **Retrieval is the accuracy-per-token frontier.** Top-5 hybrid retrieval equals
  whole-corpus scanning within noise (113/120 vs 111/120) at **~29× fewer tokens
  per correct answer** (9.5K vs 279.5K). The claim is equal accuracy, not higher.
- **Selection, not reading, is the bottleneck.** The model reads a 1M-token pile
  at 74/75 when the answer is placed in it, but answers only 3/50 when the right
  page is buried in a *random* 128K slice — while a *retrieved* 103K pile scores
  49/50 at the same token budget.
- **Mess makes scanning collapse.** On Kubernetes issue threads, retrieval holds
  (hybrid 0.808 correct) while whole-corpus scan drops to 0.325 with 67%
  refusals (part-count confound stated in the study).
- **Decomposition beats autonomy.** A model-driven tool loop beats one-shot RAG
  by 23 points on multi-hop questions, but not a fixed two-subquery split
  (+3 pts, n.s.) — and the fixed split is the cheapest arm.
- **Giving an agent the retrieval tool is the biggest lever measured:** 0.533 →
  0.983 (+45 pts), zero fabricated citations, one miss in 60.

## Results

### 1 · Retrieval benchmark — docs corpus (frozen eval v1, `eval/questions.jsonl`)

| system | recall@5 (answerable) | answer correct (/120) | false confidence (/30 traps) |
|---|---:|---:|---:|
| dense (bge-small-en-v1.5 + FAISS) | 0.756 | 0.825 | 0.067 |
| BM25 | 0.867 | 0.908 | 0.000 |
| hybrid (RRF) | 0.878 | 0.950 | 0.067 |
| hybrid + cross-encoder rerank | 0.856 | 0.892 | 0.033 |

- 150 items: 90 answerable (stratified chunk sample), 30 multi-hop, 30 traps
  (unanswerable; must refuse). Corpus: pinned `kubernetes/website`
  snapshot-initial-v1.38 → 5,198 chunks (~3.35M tokens, chars/4 est.).
- Answerer + judge: `deepseek-flash` (1M ctx) via the DeepSeek API. Judge
  agreement with blind hand labels: 96.9% (v1) / 97.5% (v2 re-run); a
  cross-vendor second judge agrees on 49/50 correctness and 50/50 refusals.
- Recall is not accuracy: dense misses 12 pts of recall @5 vs BM25 and inherits
  the gap; reranking *hurt* end-to-end accuracy (107 vs 114 correct).

### 2 · Long-context study — can "stuff the prompt" replace retrieval? (H1, H2)

| strategy | n | correct | false-conf | prompt tok/q | tokens/correct |
|---|---:|---:|---:|---:|---:|
| hybrid top-5 | 120 | 0.942 | 0/30 | 7.1K | 9.5K |
| hybrid top-50 | 50 | 1.000 | 0/25 | 60.5K | 90.9K |
| hybrid top-200 | 50 | 0.980 | 0/25 | 103.1K | 157.9K |
| whole-corpus scan (map/reduce, 4 parts) | 120 | 0.925 | 0/30 | 206.7K | 279.5K |
| random ~128K slice | 50 | 0.060 | 0/25 | 124.5K | 3.1M |
| random ~1M slice | 50 | 0.500 | 0/25 | 961.7K | 2.9M |
| oracle: gold placed in ~1M pile (diagnostic) | 75 | 0.987 | — | 965.0K | 978.2K |

- **H1 hybrid-5 vs scan-1m: within noise** — delta +0.017, CI [−0.033, +0.067],
  p=0.754. "Equal accuracy at ~29× fewer tokens." Multi-hop identical (24/30).
- **H2 hybrid-k200 vs random-128k: selection effect proven** — 49/50 vs 3/50,
  delta +0.92, CI [+0.84, +0.98], p≈2.8×10⁻¹⁴ (discordant 46–0). The pair is
  near-matched (n=50 per rung), not exactly equal.
- Oracle position scores: start 25/25, middle 24/25, end 25/25 — strong evidence
  on this test set, not a universal long-context guarantee.
- Zero confident bluffs across 160 trap evaluations in the six arms that ran
  traps. Cost: ≈ $20 for this study (see `docs/project-log.md` §13);
  data: `results/longcontext_v1.json`.

### 3 · Second corpus — Kubernetes issue threads (frozen eval v2, `eval/questions_issues.jsonl`)

| arm | docs recall@5 (ans) | docs correct | issues recall@5 (ans) | issues correct |
|---|---:|---:|---:|---:|
| dense | 0.756 | 0.825 | 0.933 | 0.725 |
| BM25 | 0.867 | 0.908 | 0.922 | 0.800 |
| hybrid | 0.878 | 0.950 | 0.956 | 0.808 |
| hybrid + rerank | 0.856 | 0.892 | 0.933 | 0.700 |
| whole-corpus scan-1m | — | 0.925 | — | 0.325 |

- Corpus: 11,044 filtered `kubernetes/kubernetes` closed issue threads → 12,866
  chunks ≈ 8.7M tokens (~2.6× docs, same chunk granularity; pin =
  `data/manifests/k8s-issues-v1.json`). 150 fresh questions, audited blind
  (148 keep + 6 fix decisions, blind re-answer 120/120).
- The inversion is the finding: recall *rises* (0.92–0.96) while end-to-end
  correctness falls (0.70–0.81) — the hard part on conversational text is
  answering from found chunks, not finding them.
- **H3 hybrid vs dense: supported** — +8.3 pts, CI [+2.5, +15.0], p=0.0129; the
  gap is almost all multi-hop (12/30 vs 4/30).
- **H4 hybrid vs scan: supported** — +48.3 pts, CI [+39.2, +57.5], p≈1×10⁻¹⁶;
  scan collapsed to 39/120 correct, 80 refused, 1.38M tokens/correct.
- Fairness caveat: issues scan ran 12 parts vs docs 4 (corpus is 2.6×) — part
  count is a confound for the scan collapse. Zero false confidence in every arm.
  Data: `results/{benchmark,generation,scan}_issues_v1.json`,
  `results/interaction_v1.json`, `results/stats_issues_v1.json`.

### 4 · Agentic retrieval — does the model's own loop beat a fixed pipeline? (H5, H6)

Frozen multi-hop set `eval/questions_multihop60.jsonl` (60 questions, each with
two `subclaims` carrying gold chunk ids). Caps: 6 tool calls / 25K prompt tokens
per episode.

| arm | correct (/60) | refused | tool calls/ep | subclaim coverage | tokens/correct |
|---|---:|---:|---:|---:|---:|
| one-shot retrieve | 0.667 | 0.200 | 1.0 | 0.725 | 6,175 |
| static decompose (2–3 subqueries → merge) | 0.867 | 0.083 | 2.6 | 0.833 | 5,750 |
| model-driven tool loop | **0.900** | 0.000 | 2.05 | 0.842 | 9,969 |

- **H5 tool-loop vs one-shot: supported** — +23.3 pts, CI [+11.7, +35.0],
  p_holm 0.0010. **H6 tool-loop vs static decompose: NOT supported** — +3.3 pts,
  CI [−5.0, +13.3], p_holm 0.73. The win is in decomposition, not autonomy.
- Honesty: 1/30 false confidence in the loop's trap arm (the project's first
  bluff, q115); one malformed citation id (truncated prefix of a *retrieved*
  chunk — zero fabricated sources). Spend $0.55.
  Results: `results/agentic_v1.json`, protocol `docs/agentic_protocol_v1.md`.

### 5 · MCP server + agent-side ablation (H7)

The retrieve tool packaged as an MCP server over streamable HTTP; the ablation
gives a generic agent that tool versus no tools at all (60 seed-88 scored v1
questions: 45 answerable + 15 multi-hop).

| arm | correct (/60) | refused | tool calls/ep | tokens/correct |
|---|---:|---:|---:|---:|
| no tools (plain deepseek-flash) | 0.533 | 0.317 | 0 | 167 |
| with the MCP `search_docs` tool | **0.983** | 0.000 | 1.87 | 8,320 |

- **H7 MCP tool vs no tool: supported** — +45.0 pts, CI [+31.7, +58.3],
  p≈1.1×10⁻⁷ (discordant 28–1). Answerable 45/45 vs 27/45; multi-hop 14/15 vs
  5/15. Zero fabricated citations, zero refusals, one miss (q129).
- HTTP smoke: 10/10 answered over the bearer-authenticated streamable-HTTP
  transport (19 tool calls). Spend $0.13.
  Results: `results/agent_ablation_v1.json`, protocol
  `docs/mcp_ablation_protocol_v1.md`.

### Hypothesis ledger

| # | contrast | n | Δ | 95% CI | p | verdict |
|---|---|---:|---:|---|---:|---|
| H1 | docs: hybrid-5 vs whole-corpus scan | 120 | +1.7 pts | [−3.3, +6.7] | 0.754 | not supported — equal within noise |
| H2 | docs: hybrid-k200 vs random-128K | 50 | +92.0 pts | [+84.0, +98.0] | 2.8×10⁻¹⁴ | supported |
| H3 | issues: hybrid vs dense | 120 | +8.3 pts | [+2.5, +15.0] | 0.0129 | supported |
| H4 | issues: hybrid vs scan | 120 | +48.3 pts | [+39.2, +57.5] | 1.1×10⁻¹⁶ | supported |
| H5 | agentic: tool-loop vs one-shot | 60 | +23.3 pts | [+11.7, +35.0] | 0.0010 (Holm) | supported |
| H6 | agentic: tool-loop vs decompose | 60 | +3.3 pts | [−5.0, +13.3] | 0.727 (Holm) | not supported |
| H7 | ablation: MCP tool vs no tool | 60 | +45.0 pts | [+31.7, +58.3] | 1.1×10⁻⁷ | supported |

Two-sided exact McNemar p-values; paired bootstrap CIs (10,000 resamples, seed
88, alpha 0.05); Holm-adjusted where a family has two tests. Supported ⇔
p < 0.05 and CI excludes 0 — rule fixed in each pre-registration.

## Design notes

- **Frozen eval sets** (never edited; changes are new version files; each sha is
  pinned in a gate test):

  | set | file | items | sha256 |
  |---|---|---|---|
  | v1 docs | `eval/questions.jsonl` | 150 (90/30/30) | `34f18e37…` |
  | v2 issues | `eval/questions_issues.jsonl` | 150 (90/30/30) | `ae1c9e9f…` |
  | v3 multi-hop | `eval/questions_multihop60.jsonl` | 60 | `b22c8b4b…` |

- **Question authoring**: seeded stratified chunk sample, one question per
  chunk, 5-token verbatim-leak limit, traps with 0-hit absence checks; then
  validator battery → blind verifier agents (rubric allows the gold to be
  wrong) → blind re-answer from gold chunks alone. Protocol: `eval/README.md`
  and `docs/eval_authoring_protocol.md`; audit decisions in `eval/*audit*` and
  `eval/reanswer_check*`.
- **Per-question exports** are sha-pinned and every published statistic is
  recomputed from them by a test (`tests/test_*gate.py`).
- **Pre-registrations**: `docs/stats_plan_v1.md` (H1/H2),
  `docs/stats_plan_issues_v1.md` (H3/H4), `docs/agentic_protocol_v1.md`
  (H5/H6), `docs/mcp_ablation_protocol_v1.md` (H7).

## MCP server

The agent's retrieve tool is exposed as an MCP server over streamable HTTP:

    uv run python -m retrieveval.mcp.server --port 8765     # needs the docs corpus built (Run it)

- Tools: `search_docs(query, k≤5)` (hybrid retrieval over the pinned docs
  corpus) and `get_chunk(chunk_id)`. Deliberately no `answer()` tool: a model
  call per external tool call would spend whoever runs the server's API budget.
- Auth: static bearer keys (`RETRIEVEVAL_MCP_KEYS="tok1,tok2=alice"`);
  per-key token-bucket rate limit (default 30 burst, 1/s refill); an empty
  bucket returns a 429-shaped tool error with retry-after. Full OAuth 2.1 is
  explicitly out of scope.
- Telemetry: one OTel GenAI-semantic-convention-shaped JSON span per tool call
  (`gen_ai.*` attributes plus a custom `gen_ai.cost.usd` = 0.0, a field the
  convention still lacks); `RETRIEVEVAL_MCP_LOG=spans.jsonl` to persist.
- Deploy: `deploy/Dockerfile` + `deploy/fly.toml` (fetch + chunk + dense index
  built at image build time; serves on :8765; set `RETRIEVEVAL_MCP_KEYS` as a
  secret). Not yet deployed to a public URL (needs a hosting account) — the
  HTTP transport itself is exercised by `tests/test_mcp_server.py` (401
  without bearer) and the ablation smoke.

## Layout

    src/retrieveval/
      ingest/       fetch.py · chunk.py · issues_fetch.py · issues_chunk.py
      retrieval/    bm25 · dense (bge-small-en-v1.5 + FAISS) · hybrid (RRF) · rerank (cross-encoder)
      evaluation/   metrics (recall@k, MRR, nDCG@k) + benchmark CLI
      generation/   answerer · judge · CLI (incl. long-context arms: random / oracle / scan)
      agentic/      tool-use loop (capped retrieve tool) · static decompose · subclaim verify · metrics
      mcp/          FastMCP server: search_docs · get_chunk · bearer keys · rate limit · GenAI spans
      longcontext.py  seeded piles, oracle placement, corpus partitioning, gold diagnostics
      analysis.py  per-arm aggregation: correctness, honesty, token economics, paired-arms tests
      llm.py        OpenAI-compatible chat client (DeepSeek via urllib, no SDK; tools via chat_turn)
    eval/           frozen sets (questions.jsonl · questions_issues.jsonl · questions_multihop60.jsonl) · protocols · audit logs
    scripts/        launchers (day1/2 · corpus2 · agentic · ablation) · validators · stats runners
    tests/          offline gate suite + live groundedness gate
    deploy/         Dockerfile + fly.toml for the MCP server
    results/        benchmark/generation/longcontext/agentic/ablation/stats json + per-question exports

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

    # corpus 2: Kubernetes issues (--corpus issues on the shared CLIs)
    GITHUB_TOKEN=$(gh auth token) uv run python -m retrieveval.ingest.issues_fetch
    uv run python -m retrieveval.ingest.issues_chunk
    uv run python -m retrieveval.retrieval dense --corpus issues --build
    uv run python scripts/sample_issues_chunks.py
    uv run python scripts/audit_questions.py            # review the draft questions
    uv run python scripts/audit_questions.py --apply    # write eval/questions_issues.jsonl
    uv run python scripts/validate_questions.py eval/questions_issues.jsonl --corpus issues
    uv run python scripts/launch_corpus2.py             # the corpus-2 experiment

    # agentic study, MCP server, agent-side ablation
    uv run python scripts/launch_agentic.py             # Phase C experiment
    uv run python -m retrieveval.mcp.server --port 8765 # MCP server (streamable HTTP)
    uv run python scripts/launch_agent_ablation.py      # Phase D ablation

    uv run pytest -q

## Status & roadmap

- **Milestones 1–5: done** — retrieval benchmark · long-context study · second
  corpus (issues) · agentic retrieval · MCP server + ablation. 135 commits,
  CI-gated.
- **Tests**: 107 (106 offline — reproduce every published number from the
  tracked exports without an API key; CI additionally runs the live groundedness
  gate with the owner's key). Fresh-clone verified: `uv sync` → fetch → chunk →
  offline suite passes and BM25 reproduces the published numbers.
- **Not yet**: public deployment of the MCP server (needs a hosting account).
- **Roadmap**: Phase E — write-up, Zenodo DOI, `v1.0.0` tag. Parked: C++ BM25,
  a FastAPI frontend, a third corpus.

Full narrative log (all protocols, crash post-mortems, decisions):
`docs/project-log.md`.
