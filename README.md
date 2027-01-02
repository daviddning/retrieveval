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

| strategy | n | correct | false-conf | prompt tokens/question | tokens/correct |
|---|---:|---:|---:|---:|---:|
| retrieval, hybrid top-5   | 120 | 0.942 | 0/30 | 7.1K   | 9.5K   |
| retrieval, hybrid top-50  | 50  | 1.000 | 0/25 | 60.5K  | 90.9K  |
| retrieval, hybrid top-200 | 50  | 0.980 | 0/25 | 103.1K | 157.9K |
| whole-corpus scan (no retrieval) | 120 | 0.925 | 0/30 | 206.7K | 279.5K |
| random ~128K slice | 50 | 0.060 | 0/25 | 124.5K | 3.1M |
| random ~1M slice   | 50 | 0.500 | 0/25 | 961.7K | 2.9M |
| oracle: needle guaranteed in ~1M pile | 75 | 0.987 | — | 965.0K | 978.2K |

- Oracle is a diagnostic control: it uses the answer key to place the right passage in the pile;
  it tests reading, not a usable retrieval strategy. Position scores were start 25/25, middle
  24/25, end 25/25 — strong evidence on this test set, not a universal long-context guarantee.
- The no-retrieval scan is map/reduce across four corpus-ordered parts (not one giant prompt).
  It is close in observed accuracy to top-5 but uses ~29x the total tokens per correct answer.
- The selection pair is near-matched, not exactly equal: hybrid top-200 used ~103K prompt tokens/q
  and got 49/50 right; random ~128K used ~124K and got 3/50 right (one additional wrong answer,
  46 refusals). The rungs have 50 questions each; treat them as suggestive, not definitive.
- Zero confident bluffs across 160 trap evaluations in the six arms that included traps.
- Saved usage shows 125.75M prompt-cache hits and 72.69M misses. Cache-aware off-peak pricing
  estimates $11.31 for logged arm calls only; smoke, judge validation and failed attempts were not
  fully logged, so this is not the exact total account spend.
- Full protocol, pre-registrations, crash post-mortems, and conclusions: `docs/project-log.md` §13;
  data: `results/longcontext_v1.json`.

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
    tests/          offline gate suite + CI live groundedness gate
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

## Status

Milestone 1: retrieval + generation measured on the frozen set; CI gate in place.
Milestone 2: long-context baseline + cost-accuracy frontier — done (see the v2 table above).
Milestone 3: second corpus (k8s issue threads, 12.9K chunks, ~8.7M tokens) — done.
Frozen questions: eval/questions_issues.jsonl (sha ae1c9e9f…); results:
results/{benchmark,generation,scan}_issues_v1.json + the corpus × system
interaction table (results/interaction_v1.json) + pre-registered tests
(results/stats_issues_v1.json; docs/stats_plan_issues_v1.md).
Headline: retrieval holds up on messy issue threads (hybrid 0.808 correct;
H3 hybrid > dense +8.3 pts, supported) while whole-corpus scan collapses
(0.325 correct, 67% refusals; H4 hybrid > scan +48.3 pts, supported);
zero false confidence on traps in every arm.
Milestone 4: agentic retrieval study (docs multi-hop, frozen eval/questions_multihop60.jsonl,
sha b22c8b4b…; protocol docs/agentic_protocol_v1.md) — done.
Tool-loop (model-driven retrieve, caps 6 calls / 25K tokens) 0.900 vs oneshot 0.667
(H5 +23.3 pts, CI [+11.7,+35.0], p_holm 0.0010, supported); vs static decompose 0.867
(H6 +3.3 pts, CI [-5.0,+13.3], p_holm 0.73, not supported). Tokens/correct: 9,969
(tool-loop) vs 6,175 (oneshot) vs 5,750 (decompose). Traps: 1/30 false confidence
(the loop bluffed once, q115); one malformed citation id (truncated prefix of a
retrieved chunk - not a fabricated source). Results: results/agentic_v1.json.
Milestone 5: MCP server + agent-side ablation (docs/mcp_ablation_protocol_v1.md) — done.
Generic agent with the MCP search tool 59/60 = 0.983 vs the same agent with no
tools 32/60 = 0.533 (H7 +45.0 pts, CI [+31.7,+58.3], p_exact 1.1e-7, supported;
answerable 45/45 vs 27/45, multi-hop 14/15 vs 5/15). Zero fabricated citations,
1.9 tool calls/episode, +8.3K tokens/correct; HTTP smoke 10/10 through the
streamable-HTTP transport with bearer auth. Results: results/agent_ablation_v1.json.
Not yet: public deployment (needs a hosting account).

## MCP server

The Phase C retrieve tool is exposed as an MCP server over streamable HTTP:

    uv run python -m retrieveval.mcp.server --port 8765     # needs the docs corpus built (Run it)

- Tools: `search_docs(query, k<=5)` (hybrid retrieval over the pinned docs
  corpus) and `get_chunk(chunk_id)`. Deliberately no `answer()` tool: a model
  call per external tool call would spend the API budget of whoever runs the
  server.
- Auth: static bearer keys (`RETRIEVEVAL_MCP_KEYS="tok1,tok2=alice"`);
  per-key token-bucket rate limit (default 30 burst, 1/s refill); an empty
  bucket returns a 429-shaped tool error with retry-after. Full OAuth 2.1 is
  explicitly out of scope.
- Telemetry: one OTel GenAI-semantic-convention-shaped JSON span per tool
  call (`gen_ai.*` attributes plus a custom `gen_ai.cost.usd` = 0.0, a field
  the convention still lacks); `RETRIEVEVAL_MCP_LOG=spans.jsonl` to persist.
- Deploy: `deploy/Dockerfile` + `deploy/fly.toml` (fetch + chunk + dense
  index built at image build time; serves on :8765; set
  `RETRIEVEVAL_MCP_KEYS` as a secret). Not yet deployed to a public URL
  (needs a hosting account) — the HTTP transport itself is exercised by
  `tests/test_mcp_server.py` and the ablation smoke.
