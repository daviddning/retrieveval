# MCP ablation protocol v1 (pre-registered)

Registered before the ablation has run. Question: does a generic LLM agent
answer better WITH the RetriEval MCP search tool than WITHOUT any tools?

## Data

60-question sample of the 120 scored questions in the frozen v1 docs eval
(`eval/questions.jsonl`, sha256
`34f18e37f462a8115c24c8dcbafd4503c62efdffab8623f232fd6e7dd50da09f`):
`sorted(scored ids)` then `random.Random(88).sample(ids, 60)` — the sampled
ids are recorded in `results/agent_ablation_v1.json`.

## Arms (same model deepseek-flash; same judge rubric as every study)

- **no-tool**: plain chat, one completion per question (refusals via the
  NOT_IN_CORPUS marker allowed).
- **mcp-tool**: the same agent given `search_docs` via the actual MCP server
  (in-memory MCP client in-process; the tool definition is taken from the
  server's `list_tools`). Caps identical to Phase C: at most 6 tool calls and
  25K prompt tokens per episode. Answers under the standard citation and
  refusal rules.

## Hypothesis

**H7**: accuracy(mcp-tool) > accuracy(no-tool), paired on the 60 questions:
exact McNemar + 10,000-resample paired bootstrap (seed 88, alpha 0.05). The
single pre-registered test (no multiple-comparison correction needed).
Supported iff p < 0.05 AND the bootstrap CI excludes 0.

## Smoke (not part of H7)

10 questions through the streamable-HTTP transport of a locally running
server with bearer auth enabled — proves the deployed path end to end.

## Descriptive

Tool calls per episode, tokens per correct answer, refusal rates,
hallucinated-citation count.

## Artifacts

`results/agent_ablation_v1.json`, `results/per_question_ablation_v1.jsonl`.
