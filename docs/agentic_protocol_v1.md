# Agentic retrieval protocol v1 (pre-registered)

Registered before any agentic arm has run. Experiment: does model-directed
retrieval beat fixed pipelines on multi-hop questions?

## Frozen evaluation set

`eval/questions_multihop60.jsonl` - 60 multi-hop questions over the pinned
docs corpus (sha256 `b22c8b4b9f9ced9ee9431bc0529ef11173fe0e8ba65e350d9c731ef4d99978de`):
the 30 frozen v1 multi-hop items (q121-q150, verbatim from
`eval/questions.jsonl`) + 30 new items (q151-q180) drafted from a seeded
chunk-pair sample (`eval/multihop2_sample.json`, seed 20270102), validated
and blind-verified 30/30. Every row carries `subclaims`: two reference
sub-facts, each with its gold chunk id.

## Arms (same 60 questions; answerer and judge model: deepseek-flash)

- **oneshot** (baseline): hybrid retriever top-5 -> the strict answerer prompt
  (the v1 study's setting). q121-q150 rows reused verbatim from the v1 run's
  `judged_hybrid-5.jsonl`; q151-q180 answered fresh under the same prompt.
- **decompose** (static baseline): one JSON-mode call plans 2-3 search
  subqueries; hybrid top-3 per subquery, deduplicated, at most 8 passages
  shown; the strict answerer prompt answers once (no loop).
- **tool-loop** (treatment): `chat_turn` with the `retrieve(query, k<=5)`
  tool; the model decides when and what to search, within the caps, then
  answers under the same citation/refusal rules.
- **tool-loop on the 30 frozen v1 traps** (slice trap): does the agent
  refuse honestly when its tools return nothing, or bluff?

## Caps (hard, enforced in code)

- at most `MAX_TOOL_CALLS = 6` retrieve calls per episode;
- at most `MAX_PROMPT_TOKENS = 25_000` prompt tokens per episode (counted
  from API usage across turns; exceeding the cap stops tool use and forces
  the final answer);
- the launcher aborts when the live spend estimate reaches $1.50.

## Hypotheses (paired on the 60 questions; seed 88; alpha 0.05; 10,000
paired percentile bootstrap; exact McNemar; Holm over the two)

- **H5 (primary)**: accuracy(tool-loop) > accuracy(oneshot).
- **H6 (secondary)**: accuracy(tool-loop) > accuracy(decompose).

Decision rule: supported iff p_holm < 0.05 AND the bootstrap CI excludes 0.

## Descriptive outcomes (no claims)

Per-arm correctness and refusal rates; tokens per correct answer; mean tool
calls; refined-query counts (a later query differing from every earlier
one); hallucinated-citation count (citing a chunk id never retrieved; must
be 0); subclaim coverage (each arm's retrieved passages checked against the
reference subclaims, up to 8 passages per check); trap false-confidence rate.

## Artifacts

`runs/agentic_*.jsonl` (local), `results/per_question_agentic_v1.jsonl`
(tracked export), `results/agentic_v1.json`; the gate test recomputes H5/H6
from the export.
