# RetriEval — project log and mini-paper notes

Last updated: 2026-12-26
Repo: https://github.com/daviddning/retrieveval (public)
Local checkout: C:\Users\david\retrieveval
Branch: main · 48 commits · pushed (2026-12-26)
Renamed 2026-12-26: retrieval-harness -> RetriEval (repo `retrieveval`, package
`retrieval_harness` -> `retrieveval`). GitHub redirects the old repo URL.

README.md is the barebones user-facing file. This document is the long-form record:
what was built, why, how each number was produced, and what is left. Written so the
material can be turned straight into a mini-paper.

---

## 1. What the project is

A retrieval + grounding evaluation harness over a pinned Kubernetes documentation
snapshot: a frozen 150-question benchmark, four retrieval systems, a grounded
answerer + LLM judge, and a CI gate that fails when quality drops.

Honest framing (kept throughout the project): it is NOT a trained model. It is a
search system + LLM API + measurement layer. The differentiator is the evaluation
harness: hand-labelled set, ablations, LLM judge validated against hand labels, CI
regression gate.

Research questions the data is set up to answer:

- RQ1 (retrieval)  On a technical documentation corpus dense in exact tokens, how do
  BM25-only, dense-only, RRF hybrid, and hybrid + cross-encoder rerank compare on
  recall@5, MRR, nDCG@10?
- RQ2 (generation) Does the retrieval choice carry through to grounded answer quality
  (answer correctness, faithfulness, citation validity)?
- RQ3 (abstention) Can the system tell when the corpus cannot answer? (30 unanswerable
  trap questions -> false-confidence rate.)
- RQ4 (engineering) Can a small pinned benchmark + CI gates hold these numbers against
  regression?

---

## 2. Corpus

Source: https://github.com/kubernetes/website
Pin: tag `snapshot-initial-v1.38` -> commit `8f62d01ed2062adeb219eef5b0ae0494cb0ab9e5`
(2026-12-16, "Merge pull request #57502 from kubernetes/dev-1.38")
Subset read: `content/en/docs` (plus `content/en/includes` and `content/en/examples`
for shortcode resolution), English only.

Snapshot content hash: `8a60e19d975f859e6634d6c472a449364bcc1073792d724f2b083d0f19e38dab`,
defined as sha256 over "path:sha256(LF-normalized file bytes)" lines sorted by path.
The fetch checks both the commit id and this hash.

Source survey (initial reconnaissance, before any pipeline code):

- 1,776 markdown files, ~16.6 MB, ~1.91M words
- 13,698 headings, 32,324 backticked code spans, 10,836 `--flags`, 5,924 `kubectl` mentions
- 10,519 Hugo shortcodes ({{< ... >}} / {{% ... %}})

Why this corpus (decision rationale, recorded at planning time):

- Hard retrieval: heavy exact-token surface (CLI flags, API fields, config keys, error
  strings) — exactly what dense embeddings smooth over and BM25 nails; needed so the
  hybrid-vs-dense ablation shows a delta.
- Labellable without domain expertise: "what does flag X do" has an objective answer.
- Unanswerable traps are well-defined: the corpus has a clear boundary (Kubernetes docs
  only), so questions about Docker/Git/Terraform or nonexistent features are genuinely
  out of corpus.
- Structure: well-sectioned docs with headings, code blocks, reference tables — section-
  aware chunking does real work.
- One project, not a multi-tool pile: keeps the experiment controlled (topic imbalance
  and vocabulary collisions do not confound the ablation).
- Domain choice was explicitly steered away from biotech/medical; SWE-flavoured corpus.

---

## 3. Ingest and chunking (`src/retrieveval/ingest/`)

fetch.py: clones the repo at the pinned tag (shallow, sparse), checks HEAD == pin,
idempotent if the clone already sits at the commit. Output: `data/raw/kubernetes-website`
(gitignored).

chunk.py — section-aware chunking (v1):

1. Strip YAML front matter; clean Hugo shortcodes (block and inline; `{{% heading %}}`
   expanded via the i18n map: whatsnext -> "What's next", prerequisites -> "Before you
   begin", etc.); drop HTML comments, markdown images; unwrap links to their text.
2. Strip HTML tags including the generated table markup (`label`, `col`, `colgroup`,
   `caption`, `tt`, `h1`–`h6`, `u`, ... — this cleaning pass was added after a first
   run and reduced chunks 5,211 -> 5,198).
3. Code fences are preserved.
4. Split each page into sections at markdown headings. Every section block starts with
   its breadcrumb line, e.g. "Page > Heading > Subheading".
5. Pack consecutive sections into one chunk until MAX_WORDS = 600 (~800 tokens);
   sections longer than that are cut into overlapping windows (OVERLAP = 0.15).
   Manifest records `chunking: {max_words: 600, overlap: 0.15}`.
6. Stable chunk id: `<doc>#<n>` (e.g. `concepts/cluster-administration/admission-webhooks-good-practices#0`).

Chunk record fields: `id, doc, title, heading, url, text, words`.
Output: `data/processed/chunks.jsonl` (gitignored, regenerable) and the committed
manifest `data/manifests/k8s-docs-v1.38.json` (snapshot hashes, chunking params, per-doc
hashes, 1,776 doc entries).

Corpus stats after chunking:

- 5,198 chunks from 1,712 docs that produced chunks (1,776 md files in manifest)
- median 441 words, max 660, min 4
- 656 chunks under 40 words kept (13%) — mostly short reference sections
- all chunk ids unique

---

## 4. Retrieval systems

All four return top-k chunk ids + score; `systems.build_retriever(name, chunks)` is the
single factory shared by the eval CLI, generation CLI, and eyeball CLI.

BM25 (`retrieval/bm25.py`) — pure-Python Okapi BM25:
  k1 = 1.2, b = 0.75
  tokenizer: lowercase, regex `[a-z0-9]+`
  idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
  score(d) = sum over unique query terms of idf * tf*(k1+1) / (tf + k1*(1 - b + b*len(d)/avgdl))
  Purpose: keyword baseline, CI gate system, and (per docstring) correctness oracle for a
  later C++ BM25 port.

Dense (`retrieval/dense.py`):
  embedding model BAAI/bge-small-en-v1.5 (384-dim), FAISS IndexFlatIP (cosine on
  normalized vectors), 5,198 vectors. Index file `indexes/dense-bge-small-en-v1.5.faiss`
  (gitignored). Build cost on this laptop: ~13.5 min CPU in the fresh-clone run (README
  conservatively says ~20 min).

Hybrid (`retrieval/hybrid.py`):
  Reciprocal Rank Fusion over BM25 and dense top-50 lists.
  score(d) = Σ 1/(60 + rank(d)); rrf_k = 60, DEPTH = 50 candidates per ranker.

Rerank (`retrieval/rerank.py`):
  hybrid top-50 candidates rescored by cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`
  (CPU), return top-k. DEPTH = 50.

---

## 5. Evaluation set (frozen v1)

Protocol file: `eval/README.md` (committed before any labels were written).
Data: `eval/questions.jsonl` — 150 items, frozen, sha256
`34f18e37f462a8115c24c8dcbafd4503c62efdffab8623f232fd6e7dd50da09f`.

Composition:

  slice        n   notes
  answerable   90  q001–q090; one fact each; 1 gold chunk id per question
  traps        30  q091–q120; corpus cannot answer; system must refuse
  multi_hop    30  q121–q150; needs evidence from two documents; 2 gold chunk ids each

Answerable slice is stratified across doc types: concepts 25, tasks 25, tutorials 12,
reference 28.

Question record fields: `id, slice, doc_type, question, answerable, gold_answer,
relevant_chunk_ids`; traps add `trap_type` and `absence_check`.

Trap types (10 each):
  other_tool       Docker / Git / Terraform / Linux tools, not Kubernetes
  nonexistent_k8s  a feature, flag or resource that does not exist
  absent_detail    a real Kubernetes topic whose specific detail is not documented
Each trap carries an absence check: the defining term has 0 hits in chunks.jsonl.

Multi-hop slice: gold = both chunk ids, from doc-to-doc links / shared entities.

### Sampling protocol (answerable slice)

- Population: all chunks except contributor docs (`contribute/`, `doc-contributor-tools/`,
  `test`) — exclusion stated in the protocol, not hidden.
- Stratified random sample per doc type, fixed seed 20261223; draw recorded in
  `eval/sample.json` (allocation, sample ids, and a reserve draw).
- A sampled chunk that cannot support a question (e.g. a "What's next" link list) is
  skipped and replaced by the next reserve chunk of the same stratum.
- Questions are written only from sampled chunks — no cherry-picking of easy pages.

### Writing rules (bias controls)

1. One question per sampled chunk, written in a normal user's voice, not the docs' voice.
   No >=5-word substring copied from the chunk; exact tokens (a flag, a field name)
   allowed only when the question is about that token.
2. The answer must be fully supported by the chunk alone. Gold answer <= 2 sentences,
   no hedging.
3. No yes/no questions, no "according to the docs" phrasing, no compound asks.
4. Gold chunk set = every chunk that genuinely answers the question. Start from the
   source chunk; a leak pass adds any other chunks that also answer (or the question is
   dropped if the answer is smeared across too many chunks).
5. Questions are never written from retrieval results. The writers did not look at what
   BM25 / dense return while labelling.

### Validation before freeze

1. Schema check (script): every field present, ids exist in the corpus.
2. Verbatim-leak check: longest common token run between question and its gold chunk
   <= 5 tokens (except deliberate exact-token asks).
3. Support check: gold answer entailed by gold chunk text; no contradiction.
4. Blind re-answer pass: each question re-answered from the gold chunk(s) alone; must
   match the gold answer; mismatches fixed or dropped.
5. Duplicate check: no near-duplicate questions (token Jaccard threshold).
6. Freeze: sha256 recorded; no edits after the first tuning run. Changes would be a new
   version (questions_v2.jsonl), never a silent edit.

The set was built in commits: pilot 18 items -> 73 + 5 answerable -> 26 traps -> 23 + 5
multi-hop -> renumbered slices -> frozen (`c74e21b`), checksum written to eval/README.md
(`534a4df`).

---

## 6. Grounded answerer and LLM judge (`src/retrieveval/generation/`)

LLM client: `llm.py` — hand-rolled OpenAI-compatible chat-completions client over
urllib (no SDK). Model default `deepseek-flash`, base URL default
`https://api.deepseek.com/v1`; temperature 0.0, retries 3, `thinking: disabled`,
optional JSON response mode. Key from env or repo `.env` (gitignored).

Answerer (`generation/answerer.py`):
- Input: question + top-5 retrieved passages, each rendered as `Passage [chunk_id]`.
- System prompt (verbatim):
    "You answer questions about Kubernetes using ONLY the provided documentation passages.
     Rules:
     - Use only facts stated in the passages.
     - Cite the passage id in square brackets after each claim, e.g. [concepts/workloads/pods/init-containers#2].
     - If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS
     - Keep the answer short: 1-3 sentences."
- Refusal marker: `NOT_IN_CORPUS`. Citations parsed from `[id]` and kept only if the id
  is one of the passages actually shown.
- Run on all 150 items (120 answerable + 30 traps) per system, k = 5 passages.
- max_tokens 800.

Judge (`generation/judge.py`):
- Same model family: `deepseek-flash`, temperature 0, JSON output mode.
- For answerable/multi-hop items: shown the question, the gold answer, the passages the
  system was shown, and the system's answer; returns exactly:
    faithful   every factual claim in the answer is supported by the provided passages
    correct    answer matches the gold answer in meaning and covers what was asked
               (a refusal counts as false)
    citation_ok  cited passage ids support the answer's claims (a refusal counts as true)
    refused    the answer declines / says the passages do not contain the answer
- For traps: a separate prompt asking only whether the system refused (true) or gave an
  actual answer, even a hedged one (false).
- `summarize_rows`: faithfulness and citation_ok are computed over *answered* items only;
  correct_rate and refused_rate over the 120 answerable+multi-hop; false-confidence rate
  = fraction of the 30 traps judged not refused.
- Parse failure: a verdict that does not parse as JSON now aborts the run (added in the
  review pass); previously it was silently ignored by the aggregation.

### Judge validation

`eval/judge_validation.jsonl` + `eval/judge_validation_summary.json`:
- 20 answers hand-labelled by Phos (assistant), blind to the judge's verdicts; sampling
  seed 20261224.
- Agreement: correct n=12, agree 11 (91.7%); refused n=20, agree 20 (100%);
  overall 31/32 = 96.9%.
- Caveat: single labeller (not a Kubernetes expert), n=20. This is a sanity check, not a
  guarantee.

---

## 7. Metrics

Retrieval (`evaluation/metrics.py`, pure code):
- recall@k  = |top-k ∩ relevant| / |relevant|   (k = 5; 1 or 2 gold chunks per question)
- MRR       = 1 / rank of first relevant chunk (0 if absent from the top-10 list scored)
- nDCG@k    = DCG / IDCG with binary gains, discount 1/log2(rank+1)   (k = 10)
- Computed on the 120 scored questions (90 answerable + 30 multi-hop); traps are excluded
  from retrieval metrics (they need generation to score).

Generation (`generation/judge.py::summarize_rows`):
- correct_rate           of 120 answerable + multi-hop
- faithful_rate          of answered items only
- citation_ok_rate       of answered items only
- refused_rate           of 120 answerable + multi-hop
- false_confidence_rate  of 30 traps

---

## 8. Results — frozen eval v1

Source of truth: `results/benchmark_v1.json` (retrieval),
`results/generation_v1.json` (generation), both keyed to eval sha 34f18e37...

### Retrieval (n=120 scored; 90 answerable / 30 multi-hop)

  system   slice        n   recall@5   MRR    nDCG@10
  dense    overall     120    0.688   0.554   0.593
  dense    answerable   90    0.756   0.554   0.625
  dense    multi_hop    30    0.483   0.553   0.500
  bm25     overall     120    0.812   0.731   0.731
  bm25     answerable   90    0.867   0.708   0.755
  bm25     multi_hop    30    0.650   0.801   0.660
  hybrid   overall     120    0.821   0.720   0.729
  hybrid   answerable   90    0.878   0.704   0.756
  hybrid   multi_hop    30    0.650   0.769   0.649
  rerank   overall     120    0.796   0.681   0.700
  rerank   answerable   90    0.856   0.685   0.738
  rerank   multi_hop    30    0.617   0.668   0.589

Answerable slice by doc type (recall@5 / MRR / nDCG@10):

  system   concepts (25)      tasks (25)        tutorials (12)    reference (28)
  dense    0.880/0.642/0.712  0.720/0.486/0.588 0.750/0.478/0.545 0.679/0.569/0.614
  bm25     0.920/0.761/0.810  1.000/0.813/0.860 1.000/0.861/0.897 0.643/0.501/0.553
  hybrid   0.920/0.793/0.826  1.000/0.717/0.789 0.833/0.687/0.762 0.750/0.619/0.660
  rerank   1.000/0.788/0.840  1.000/0.825/0.868 0.667/0.429/0.525 0.679/0.579/0.620

Diagnostics (`benchmark_v1.json` diagnostics block):
- hybrid recall@50 over the scored set: 0.954  (ceiling check for the reranker's 50
  candidates)
- rerank: cross-encoder/ms-marco-MiniLM-L-6-v2, depth 50

### Generation (answerer + judge, deepseek-flash, top-5 passages)

  system   correct   faithful  citation_ok  refused(ans)  traps  false_conf
  bm25     0.908     1.000     1.000        0.075         30     0.000
  dense    0.825     1.000     1.000        0.125         30     0.067
  hybrid   0.950     1.000     1.000        0.033         30     0.067
  rerank   0.892     1.000     1.000        0.075         30     0.033

(n_answerable = 120 for all four; results/generation_v1.json carries the unrounded
values: dense correct 0.825, bm25 0.90833, hybrid 0.95, rerank 0.89167.)

### Observations (readings of the above; not yet significance-tested)

- BM25 beats dense on this corpus on every retrieval metric: answerable recall@5 0.867
  vs 0.756, MRR 0.708 vs 0.554, nDCG@10 0.755 vs 0.625; multi-hop 0.650 vs 0.483.
  This is the exact-token hypothesis behaving as predicted (flags, field names).
- Where dense does relatively well: reference docs (0.679 vs BM25 0.643) — BM25's
  weakest slice. BM25 owns tasks and tutorials (1.000 recall@5 both).
- RRF hybrid gives the best answerable recall@5 (0.878) and the best answer correctness
  (0.950), but its MRR/nDCG are not better than BM25-alone (0.704 vs 0.708; 0.756 vs
  0.755). Fusing gains coverage at k=5, not early-precision.
- Cross-encoder rerank (stock MS MARCO MiniLM, no tuning) HURTS overall: answerable
  recall@5 0.856 < hybrid 0.878, MRR 0.685. It improves concepts/tasks but crushes
  tutorials (0.667 vs hybrid 0.833). Candidate ceiling is not the bottleneck (hybrid
  recall@50 = 0.954), so ranking is where it loses.
- False-confidence on 30 traps: BM25 0/30, dense 2/30, hybrid 2/30, rerank 1/30.
  With n=30, one trap = 0.033 — differences are within noise; state that in the paper.
- faithfulness and citation_ok are 1.000 for every system — a ceiling. The strict
  answerer prompt (use only the passages, cite or refuse) makes these non-discriminative
  at top-5; correctness of the gold answer is where systems differ.
- rejected/refused: the answerer refuses more when retrieval is weaker (dense 12.5%,
  hybrid 3.3%), consistent with retrieval quality driving abstention behavior.

---

## 9. Engineering and reproducibility

Stack: Python 3.12 (`.python-version`), uv for env/deps (`uv.lock` committed),
hatchling build backend, package `retrieveval` under `src/`.
Dependencies: pyyaml, sentence-transformers, faiss-cpu, pytest (dev), ruff (dev).

Package layout:

  src/retrieveval/
    ingest/      fetch.py, chunk.py
    retrieval/   bm25.py, dense.py, hybrid.py, rerank.py, __main__.py (eyeball CLI)
    evaluation/  metrics.py, runner.py, __main__.py (benchmark CLI)
    generation/  answerer.py, judge.py, __main__.py (answer/judge/report CLI)
    llm.py       DeepSeek chat client
    systems.py   retriever factory
    corpus.py    load_chunks
    paths.py     repo paths
  scripts/sample_eval_chunks.py  stratified sampler (seed 20261223)
  eval/        questions.jsonl, sample.json, README.md, baselines/v1.json,
               judge_validation.jsonl, judge_validation_summary.json
  results/     benchmark_v1.json, generation_v1.json
  data/manifests/k8s-docs-v1.38.json   (committed; raw/processed/indexes/runs are not)
  tests/       test_metrics.py, test_retrieval_gate.py, test_groundedness_gate.py
  .github/workflows/ci.yml

CLI:

  uv run python -m retrieveval.ingest.fetch
  uv run python -m retrieveval.ingest.chunk
  uv run python -m retrieveval.retrieval dense --build
  uv run python -m retrieveval.retrieval bm25 "query" -k 5    # eyeball CLI
  uv run python -m retrieveval.evaluation bm25                # bm25|dense|hybrid|rerank
  uv run python -m retrieveval.generation answer --system hybrid
  uv run python -m retrieveval.generation judge  --system hybrid
  uv run python -m retrieveval.generation report
  uv run pytest -q

CI gate (tests/) — what is pinned and how:
- test_eval_set_is_frozen: sha256 of eval/questions.jsonl (CRLF-normalized) must equal
  the hash in eval/baselines/v1.json; guards the frozen set.
- test_bm25_retrieval_gate: BM25 answerable recall@5 / MRR / nDCG@10 and multi-hop
  recall@5 must stay within EPS = 0.005 of the pinned baseline
  (0.867 / 0.708 / 0.755 / 0.650; overall recall 0.812).
- test_false_confidence_gate (opt-in): runs BM25 -> answerer -> judge on the 30 traps via
  the live API (~60 calls), rate must be <= baseline 0.0 + TOL 0.04 (one trap allowed);
  skipped automatically when DEEPSEEK_API_KEY is absent.
- test_metrics.py: unit tests for recall_at_k / mrr / ndcg_at_k.
- BM25 is the gate system because it is fast (a couple of seconds) and deterministic;
  dense/hybrid/rerank need the FAISS index (~14–20 min CPU build) and are rebuilt by hand.

GitHub Actions (.github/workflows/ci.yml): ubuntu-latest; actions/checkout@v7;
astral-sh/setup-uv@v10.4.2; uv sync; ruff check + ruff format --check; fetch + chunk the
pinned snapshot; pytest -q with DEEPSEEK_API_KEY wired from secrets.
Status: earlier CI run passed (5 passed, 1 skipped — the groundedness gate skipped
because the repo has no DEEPSEEK_API_KEY secret configured). The lint step was added in
the review pass and is not yet exercised on GitHub (commits not pushed yet).

Review pass (11 commits, after milestone 1):
- added ruff (config in pyproject: line-length 100, target py312) and formatted the code
- fixed remaining lint findings (subprocess capture_output; startswith tuple)
- eyeball CLI now uses systems.build_retriever; docstring fixed
- dropped write-only dense index meta file
- judge run now aborts on an unparsable verdict instead of silently dropping it
- added .env.example; .gitignore ignores .env.* but not .env.example; dist/ ignored
- README: .env setup line, eyeball CLI line, headline column labels clarified
- CI: ruff check + format check step
- test hash normalizes CRLF before hashing (a fresh Windows clone failed it otherwise)
- .gitattributes `* text=auto eol=lf` (Windows clone showed the regenerated manifest as
  modified purely due to line endings)

Fresh-clone verification (clone of the local repo into a temp dir, README followed):
uv sync ok; ingest.fetch 5.2 s; ingest.chunk 18.5 s; retrieval dense --build ~13.5 min;
pytest 6 passed in 50.7 s (with live-API key); evaluation dense/hybrid reproduce the
frozen numbers; generation answer/judge/report on hybrid gives n=120 correct=0.950
faithful=1.000 citation=1.000 refused=0.033 traps=30 false_conf=0.067; ruff clean.

Secrets: repository history scanned (all blobs + tracked files) — 0 hits; .env has never
been committed; only .env.example (placeholders) is tracked.

Commit history in phases (46 commits):
  scaffold 6c40d2f -> ingest 560ec19 -> retrieval baselines 01edf60 -> eval protocol +
  sampler 33001ac/864e692/d0b057f -> pilot set 56bf05e -> metrics/runner 6945bd8/50a7093
  -> hybrid f359dac -> rerank 236068d -> eval set build 5b6ffbb..c74e21b (freeze) ->
  retrieval ablation results ce20bfd -> generation stack 4e0c0be..610483f (incl. judge
  validation 481e370) -> CI gates 0277f4c..35afc45 -> README rewrite ec18ca1 ->
  review pass 6b2e730..c66d300.

---

## 10. Limitations / threats to validity (for the paper)

- Eval set authored by one writer (the assistant) under the protocol; mitigations are
  procedural (seeded stratified sample, leak limit, blind re-answer, freeze hash). No
  second independent labeller.
- Questions exist only for sampled chunks that "can support a question"; reserve
  replacements may bias towards more factual pages. Stated in protocol, not quantified.
- LLM judge is the same model family as the answerer (deepseek-flash), validated on only
  20 items against one labeller (96.9%). No human expert labels; no inter-rater stats.
- faithful/citation_ok are at ceiling (1.000) and therefore carry no signal.
- Single corpus, single snapshot (English docs only; no issues/PRs), single embedding
  model, single cross-encoder, one rerank depth (50), no hyper-parameter tuning
  (intentional: tuning on the eval set would void it).
- No confidence intervals or significance tests reported; n=30 traps makes false-
  confidence differences of one question (0.033) noise.
- Chunk quality: 656 chunks under 40 words retained; chunking parameters (600 words,
  0.15 overlap) were chosen once and not ablated.
- Cost/latency was not tracked; generation is 4 systems x (150 answer + 150 judge)
  = 1,200 deepseek-flash calls per full run.

---

## 11. Where we left off (2026-12-23)

Done — milestone 1:
- frozen v1 eval set (150), 4 retrieval systems measured, answerer + judge measured,
  results committed, CI gates + tests in place, README accurate, review pass done,
  fresh-clone verified.
- Local main is 11 commits ahead of origin/main — NOT pushed yet (awaiting the decision).

Open / next:
- Push the review-pass commits; then re-check GitHub Actions (new lint step).
- GitHub repo has no DEEPSEEK_API_KEY secret, so the groundedness gate skips in CI.
- README "Status — Not yet": long-context baseline + cost frontier; other corpora;
  agentic retrieval; MCP endpoint.
- Optional, from planning notes: rerank tuning (stock MS MARCO model hurts); C++ BM25 via
  pybind11 with the Python BM25 as parity oracle (the bm25 docstring names it); FastAPI
  service in front of the retriever (the original "retrieval service + CI quality gate"
  framing).
- Paper-side improvements worth doing: bootstrap confidence intervals / paired tests;
  second (human) labeller on a subset; error analysis of retrieval misses (especially
  reference doc type and multi-hop).

---

## 12. Suggested mini-paper outline

1. Introduction — RAG evaluation gap; why measure instead of demo; the exact-token
   hypothesis for technical documentation.
2. Related work — BM25 (Okapi); dense retrieval (BGE-small-en-v1.5, FAISS); RRF (Cormack
   et al., k=60); cross-encoder reranking (MS MARCO MiniLM); LLM-as-judge with validation.
3. Corpus and chunking — Section 2–3 of this log (pin, hash, stats, chunking rules).
4. Evaluation set — Section 5 (composition, sampling, bias controls, validation, freeze).
5. Systems — Section 4.
6. Answerer + judge — Section 6 (prompts in appendix; judge validation 96.9%).
7. Results — Section 8 tables (retrieval overall/slices/by doc type; generation;
   diagnostics).
8. Discussion — observations in Section 8; threats in Section 10.
9. Reproducibility — pin hashes, commands, CI gate (Section 9).
10. Limitations + future work — Section 10–11.

Artifacts to cite: eval sha 34f18e37..., snapshot commit 8f62d01e..., content hash
8a60e19d..., results/benchmark_v1.json, results/generation_v1.json,
eval/judge_validation_summary.json, eval/baselines/v1.json.

---

## 13. Long-context study — pre-registered protocol (2026-12-26)

Question: at matched token budgets, does selection intelligence (retrieval)
beat selection by brute force (stuffing)? Separately: does extraction survive
at large pile depths (RULER's advertised-vs-effective gap, measured on real QA
with a validated judge rather than synthetic needles)?

### Model and route (v2; v1 numbers remain deepseek-flash history)

- `z-ai/glm-5.3:free` via OpenRouter, free route served by Decart; window
  1,048,576 tokens (verified via OpenRouter's models API). Mandatory
  reasoning: max_tokens budgets thinking + answer (answerer 2500, judge 2000),
  temperature 0.
- Free-tier limits: 20 req/min, 1000 req/day. The study is ~4-5k calls, so
  it is scheduled across quota days in the priority order below. Measured:
  rate-limited failures barely burn daily quota (~1 counted per 2 failures).
- Cost axis: actual spend is $0 on the free route and there is no prompt
  caching, so the frontier reports actual TOKEN counts (per-call API usage);
  reference $ at list prices is illustrative only.
- Answerer prompt order changed vs v1: passages before question (cacheable
  prefix; long-context convention). All v2 arms share it. v2 numbers are
  glm-5.3 end-to-end and comparable only within v2.

### Arms (same frozen 150 questions, same judge)

| arm | passages | presence guaranteed by | n |
|---|---|---|---|
| hybrid-5 (anchor) | hybrid top-5 | ranking (v1 recall@5 0.878) | 150 |
| hybrid-k50 / k200 | hybrid top-50/200 | ranking coverage | 150 |
| random-32k/128k/512k/1m | one seeded shared corpus draw | luck (~ budget/corpus); recorded per question | 150 |
| oracle-5k | gold + ~4K filler | construction (CONTROL; uses answer key) | 120 |
| oracle-1m | gold at start/middle/end depth in 1M pile | construction (CONTROL) | 120, positions rotate by index |
| scan-1m | 4 corpus-ordered parts @ ~950K; map per part + reduce | whole corpus (4 x ~950K covers 3.35M) | 150 |

- Budgets are estimated tokens (chars/4), used ONLY to size piles; analysis
  uses each call's actual `usage.prompt_tokens`.
- Seeds: `<arm>-20261226` (+ question id for oracle piles); recorded in rows.
- Traps run in hybrid/random/scan arms (false-confidence measurement);
  oracle arms exclude them (no needle exists).
- Scan aggregation (pre-registered): answer once per part; one reduce step
  (REDUCE_SYSTEM) merges candidates; overall NOT_IN_CORPUS only if every
  part refused; per-part refusal recorded; the reduced answer is judged.
- Judge for long-context rows sees the passages the answer actually cited
  (`judge_ids`) — full-pile grading is infeasible at 1M tokens per judgment.
  Faithfulness/citation_ok grade against cited passages; correctness
  compares to the gold answer; refusal detection unchanged. Retriever arms
  are unchanged (judge sees all shown passages).

### Step-gates (each must pass before the next runs)

1. Smoke: chat + answer + judge succeed through the free route.
2. Judge re-validation (scripts/validate_judge.py) on the 20 hand-labelled
   rows: overall agreement >= 0.85 required to trust the v2 judge.
3. Anchor: hybrid-5 answer + judge over 150; correctness recorded.
4. oracle-5k sanity: correctness must be ~1.0, else the contract or judge
   is broken at small piles — fix before anything else runs.
5. Then in order: scan-1m, oracle-1m, hybrid-k50/k200, random-128k/1m,
   then the 512k/32k rungs as quota allows.

### Pre-registered predictions

- oracle-5k ~= 1.0 (sanity).
- oracle-1m < oracle-5k: extraction degrades with pile size/depth.
- hybrid-5 keeps best accuracy-per-token at small budgets; big-pile arms win
  only on marginal cost per question after the first call.
- random arms: correctness tracks gold-inclusion; bluffing rises with pile
  size ("it must be in here somewhere").
- scan: ~ oracle-at-950K minus aggregation losses; traps get 4 chances to
  bluff per question, so false confidence should exceed single-pile arms.
- Multi-hop gold pairs landing in different scan parts test the reduce
  step; reported separately.

### Analysis plan

Per arm: correctness (120), false confidence (30), refusal rate, actual
mean prompt/completion tokens, gold-inclusion, tokens per question and per
correct answer (reference $ at list prices). Oracle by depth. Scan per-part
refusal. Two cost views: cold-start vs steady-state marginal. Results to
results/longcontext_v1.json + table here + README update. Bootstrap CIs
deferred to the stats milestone; per-question outcomes stored now so they
are computable retroactively.

### v2.1 amendments — pre-run call reductions (2026-12-26)

Added after the free-route quota math made the original ~4-5k-call budget a
multi-day schedule. Committed before the first v2 experiment call ran.

1. Mechanical refusal verdicts: rows whose answer verbatim contains
   NOT_IN_CORPUS get the documented judge-rubric refusal verdict (trap:
   refused=true; answerable: correct=false, faithful/citation_ok=true)
   with no API call. Bluffs — trap answers WITHOUT the marker — are still
   judged. Cuts judge calls ~40% (anchor) to ~85% (random arms).
2. Batched scan maps: each 950K part is answered with SCAN_BATCH_SIZE=30
   questions per call (answers numbered Q1..Q30, split mechanically; a batch
   that does not split falls back to per-question calls). ~600 map calls
   become ~20. This also better matches the real "paste once, ask many"
   workflow the arm models; map-batch token usage lands in
   runs/meta_scan-1m.json for per-question attribution at analysis time.
3. Pre-registered scan aggregation (scan_finalize): every part refused ->
   final NOT_IN_CORPUS mechanically; exactly one answered -> that answer is
   final; two or more -> one reduce call.
4. Subsampling: --sample-per-slice N deterministically keeps the FIRST N
   questions of each slice. Rungs hybrid-k50/k200 and random-128k/1m run
   with N=25 (75 questions); oracle-1m with N=45 (90); oracle-5k sanity
   with N=20 (40). Anchor (hybrid-5) and scan-1m run the full 150.
5. Deferred out of study scope (not deleted): v2 re-runs of the
   bm25/dense/rerank generation anchors.

Revised budget (~): validation 20; anchor 260; oracle-5k 80; scan 160;
oracle-1m 175; hybrid-k50/k200 280; random-128k/1m 190 -> about 1,165
calls: one quota day, ~2-4h wall-clock at 20 req/min once the free pool
admits requests.

### v2.2 amendment — day split (2026-12-26, approved before Day 1 runs)

Execution split across quota days at ~500 calls each (approved by David
before any arm ran).

Day 1 (~540): smoke; judge re-validation (gate: overall agreement >= 0.85);
anchor hybrid-5, full 150 questions; oracle-5k sanity, 40 questions (gate:
correct rate >= 0.85, else stop and fix before anything else); oracle-1m,
90 questions. Day 2 (~427 + optional rungs, after the 16:00 PST reset):
scan-1m, full 150; hybrid-k200 + random-128k (the matched ~128K smart-vs-
dumb pair, 75 questions each); optional random-1m / hybrid-k50 if the
fresh quota allows.

One order swap vs v2.1: oracle-1m runs on Day 1, before scan-1m. Both are
gated by the oracle-5k sanity result, so nothing runs unvalidated; the
swap exists to balance the daily call budgets.

Deferred, not deleted: hybrid-k50, random-1m, the 512k/32k rungs, and the
v2 bm25/dense/rerank generation anchors.

Execution notes: --workers 3 against the 20/min free-route cap; the pool
patrol auto-fires smoke + judge re-validation on first admission, then the
Day 1 orchestrator runs anchor -> oracle-5k (gate) -> oracle-1m -> report
-> analysis snapshot, fail-fast at each step, sequential.

### v2.3 amendment — model back to deepseek-flash, paid route (2026-12-27)

After ~4h of continuous saturation on the free glm-5.3 shared pool (every
probe 429, limit_source upstream_provider_shared_pool), David chose to pay:
the study runs on deepseek-flash via the DeepSeek API — the same model and
route as v1. Pre-registered before any v2 call:

- Cost axis uses DeepSeek's published off-peak rates: $0.15/M input miss,
  $0.003/M cache hit, $0.60/M output (peak 2x). Pre-run forecast assumed
  the shared-pile arms would cache after the first read and that oracle-1m
  piles would be unique/mostly uncached; this was a forecast, not measured
  behavior. Actual cache hits for every arm are reported under Day 2 below.
  The pre-run whole-study estimate (~$20) is superseded by the cache-aware
  estimate from saved usage records.

- No free-tier request caps; workers raised to 6; the launcher's wait
  phase becomes a single API health check that succeeds immediately.
- deepseek-flash thinking stays disabled as in v1; the max_tokens ceilings
  (2000-2500) are harmless — actual tokens are billed.
- v2 numbers are same-model, same-route as v1, differing only by the
  documented protocol changes: passages-before-question order, cited-
  passage judging for long-context rows, mechanical refusal verdicts.
- The OpenRouter/glm-5.3:free episode (mandatory reasoning; shared-pool
  saturation) is retained above as the documented reason for this revert.

Post-crash note (2026-12-27): the first oracle-1m attempt died on a server
disconnect (RemoteDisconnected, not in the client's retry list; fixed —
network errors now retry, socket timeout raised to 600s). The answer file is
written only after an arm finishes, so the failed attempt left no partial
rows. Some parallel requests may have completed, but their usage was not
persisted; the exact charge from that attempt cannot be reconstructed.


Second post-crash note (2026-12-27): the recalibrated piles overflowed the
window — DeepSeek rejected them at 1,074,607 prompt tokens (limit 1,048,576)
because the prose-biased 4.467 sample underestimates the random-mix ratio
(~4.16-4.21 chars/token; code blocks and tables tokenize worse). CHARS_PER_
TOKEN restored to the deliberately conservative 4.0: 1M-budget piles are
~950K real tokens + formatting + completion ≈ 966K, ~80K inside the window.
The rejected 400 calls have no usage rows in saved artifacts, so their bill
is not included in the cache-aware total. Client now fails fast on
arbitrary 4xx instead of retrying. The first two passes left no per-call
usage rows, so their accepted-call count and charge are unknown; the saved
oracle-1m result comes from the later complete run.

### Day 1 results (2026-12-27, deepseek-flash, all gates passed)

Judge re-validation: 0.975 overall (39/40 vs the 20 hand-labelled rows;
correct 19/20, refused 20/20) — clears the 0.85 gate; comparable to v1's
0.969 on the same model and route.

| arm | n | correct | refused | traps | false-conf | tokens/question |
|---|---|---|---|---|---|---|
| hybrid-5 (v2 anchor) | 120 | 0.942 | 0.033 | 30 | 0.000 | ~7,121 |
| oracle-5k (sanity) | 40 | 1.000 | 0.000 | — | — | ~6,530 |
| oracle-1m (extraction) | 75 | 0.987 | 0.013 | — | — | ~965,022 |

Headline: **extraction survives the full window.** With the needle
placed in a ~965K-token pile, correctness is 74/75 = 0.987 and flat across
depth — start 25/25, middle 24/25, end 25/25. No lost-in-the-middle at
all; the single miss is an honest refusal, not a hallucination. On this
corpus and difficulty, deepseek-flash's advertised 1M context is fully
effective on real QA, not just synthetic needles.

The anchor comparison: the oracle pays ~136x the anchor's tokens per
question (965K vs 7.1K) for +0.045 correctness (0.987 vs 0.942). Whether
that gap survives when the model must FIND the needle itself (no oracle)
is exactly what Day 2's scan and random arms measure.

Anchor vs v1: 0.942 vs 0.950 on the same model/route (113/120 vs
114/120, one-question difference). We did not run a paired confidence
interval or significance test, so this is descriptive, not proof of a
regression or equivalence.

### Day 2 results + study conclusions (2026-12-27)

All pre-registered arms ran to completion: batched scan, the matched 128K
pair, and both ladder rungs. Correctness on answerable + multi-hop;
false-conf on traps; token totals come from API usage, including recorded
prompt-cache hits/misses. Cost estimate uses the DeepSeek off-peak rates
($0.003/M cache hit, $0.15/M miss, $0.60/M output).

| arm | n | correct | answered | false-conf | tokens/q | tokens/correct |
|---|---|---|---|---|---|---|
| hybrid-5 (anchor) | 120 | 0.942 | 0.967 | 0/30 | 7,121 | 9,542 |
| hybrid-k50 | 50 | 1.000 | 1.000 | 0/25 | 60,521 | 90,867 |
| hybrid-k200 | 50 | 0.980 | 1.000 | 0/25 | 103,085 | 157,873 |
| scan-1m (whole corpus) | 120 | 0.925 | 0.933 | 0/30 | 206,684 | 279,465 |
| random-128k | 50 | 0.060 | 0.080 | 0/25 | 124,493 | 3,112,817 |
| random-1m | 50 | 0.500 | 0.500 | 0/25 | 961,674 | 2,885,121 |
| oracle-5k (control) | 40 | 1.000 | 1.000 | — | 6,530 | 6,607 |
| oracle-1m (control) | 75 | 0.987 | 0.987 | — | 965,022 | 978,161 |

Conclusions, measured on this corpus/model/difficulty:

1. **Extraction works at near-million-token length on this test.** With the
   answer passage placed inside a ~965K-token context, the model got 74/75
   correct. By position it scored 25/25 at the start, 24/25 in the middle,
   25/25 at the end. That's strong evidence for this model/corpus/set, not a
   universal claim that all long-context reading is solved.
2. **The no-retrieval scan is close in observed accuracy, but much more
   token-hungry.** The full corpus was split into 4 ordered parts; the model
   scanned all parts and a reduce step combined candidates. It scored
   111/120 (0.925), versus hybrid top-5's 113/120 (0.942), with zero trap
   bluffs in either arm. Scan used ~206.7K prompt tokens/question versus
   ~7.1K for hybrid top-5 (~29x); per correct answer, ~279K vs ~9.5K. The
   30-question batches made this cheaper than one-question-at-a-time
   scanning, but one malformed batch fell back to per-question calls; the
   measured map usage was ~205.7K prompt tokens per question.
3. **Selection matters at a near-matched budget.** Hybrid top-200 used
   ~103K prompt tokens/question and got 49/50 right; a random ~128K draw
   used ~124K and got 3/50 right. Random also produced one incorrect
   answer and 46 honest refusals. This is a 50-question-per-arm result,
   not a precision estimate for every corpus.
4. **A bigger random pile helps, but does not replace selection here.** At
   ~1M tokens, random selection got 25/50 right and refused 25/50. The
   canonical gold chunk was present in only 9/50, and all 9 were answered
   correctly; of the 41 without that chunk, 16 were still answered from
   repeated facts elsewhere in the docs, while 25 were refused. No wrong
   answers in this arm. Gold-chunk presence understates evidence when the
   corpus repeats facts.
5. **Top-50 looked like the best retrieval rung in this sample.** It got
   50/50 right at ~60.5K prompt tokens/question; top-200 got 49/50 at
   ~103K. Because each rung has only 50 scored questions, treat this as a
   promising result, not a proven universal optimum.
6. **No confident bluffs on the trap cases.** Across 160 trap evaluations
   in the six arms that included traps, false-confidence was 0. The
   prediction that larger piles would increase bluffing was not supported
   by this run.
7. **Caching materially reduced billed input cost.** Saved usage totals
   show 125.75M prompt-cache-hit tokens and 72.69M cache misses. The
   cache-aware cost estimate and its limits are below.
8. **Frontier verdict**: whole-corpus scan is close in observed accuracy
   to hybrid top-5, but uses ~29x the total tokens per correct answer.
   Hybrid top-50 had 1.000 on its 50-question sample using ~3.1x fewer
   total tokens per correct answer than scan; its small sample means this
   is a promising rung, not a proven universal optimum. Billed dollars are
   cache-dependent, so compare token work first.

Cache-aware cost accounting from the saved usage records: across the eight
completed arms, 198.44M input tokens (125.75M cache hits, 72.69M misses)
and 50,916 output tokens. At off-peak DeepSeek rates this is an estimated
$11.31 for the logged arm calls. It excludes the smoke calls, judge
re-validation, and failed/partial attempts whose usage was not saved; the
exact total account spend cannot be reconstructed from arm artifacts alone.
The older `reference_prompt_usd` field in results is an all-cache-miss,
prompt-only reference, not the billed amount. The previous ~$15 / ¥108
total and claim of no cache savings are superseded by this accounting.

Multi-hop is the scan's weak spot: its 6/30 multi-hop misses are refusals,
split-needle cases whose per-part answers the reduce step could not
reassemble. The scan's other 2 answerable refusals were on the standard
answerable slice. Artifacts: results/longcontext_v1.json (8 arms), this log,
README headline. Scratch rows in runs/ (gitignored); the analysis layer
recomputes everything from them.

## Corpus-2 (issues) experiment — 2027-01-01

Second corpus: 11,044 kubernetes/kubernetes issue threads -> 12,866 chunks,
~8.7M chars/4-estimated tokens (~2.6x the docs corpus); 150 audited,
re-answer-verified (120/120) questions frozen (eval/questions_issues.jsonl,
sha ae1c9e9f...). Ran scripts/launch_corpus2.py: retrieval benchmark, 4
systems answer+judge, whole-corpus scan, summaries, interaction table.

Logged spend $7.35 (scan-1m $6.67 at an 18% prompt-cache hit rate; 4
retrieval arms + judges $0.68) — above the $4-5 estimate: the issues corpus
is bigger than planned and cached prefixes helped less than on docs.

| corpus | system | recall@5 | correct | false-conf | tokens/correct |
|---|---|---:|---:|---:|---:|
| issues | dense | 0.933 | 0.725 | 0.000 | - |
| issues | bm25 | 0.922 | 0.800 | 0.000 | - |
| issues | hybrid | 0.956 | 0.808 | 0.000 | - |
| issues | rerank | 0.933 | 0.700 | 0.000 | - |
| issues | scan-1m | - | 0.325 | 0.000 | 1,378,918 |

Pre-registered tests (docs/stats_plan_issues_v1.md; results/stats_issues_v1.json):
- H3 issues-hybrid vs issues-dense: delta +0.083, CI [+0.025, +0.150],
  p_exact 0.0129, p_holm 0.0129 -> SUPPORTED.
- H4 issues-hybrid vs issues-scan-1m: delta +0.483, CI [+0.392, +0.575],
  p_exact ~0 -> SUPPORTED.

Reading: the issues corpus was easier to recall from (BM25 recall@5 0.922 vs
0.867 on docs) but harder to answer from (best 0.808 vs 0.950), with far
more honest refusals (14-22% on the retrieval arms). The whole-corpus scan
collapsed on issue threads: 39/120 correct, 80/120 refused after the map
phase (only 2 of 120 questions had more than one per-part finding to
reconcile) at 1.38M tokens per correct answer (docs: 279K). Zero false
confidence on traps in all five arms.

Caveats: the issues corpus is ~2.6x the docs corpus (pre-admitted before the
run), so the scan arm used 12 parts vs 4 on docs — part count is a confound
for the scan drop. The retrieval arms' prompts are scale-independent (top-5
passages either way). H4's direction was pre-registered; the reading is
about this corpus as built.

Incident during the run: the first scan attempt failed with HTTP 400 — a
950K-estimated part (chars/4) measured 1,150,217 real prompt tokens on
issue text (~1.21x the estimate), tripping the 1,048,576 window. Fixed with
a per-corpus part budget (ISSUES_SCAN_PART_BUDGET = 750_000, 12 parts);
stages 1-2 were already on disk so the relaunch resumed at the scan.

Artifacts: results/benchmark_issues_v1.json, results/generation_issues_v1.json,
results/scan_issues_v1.json, results/interaction_v1.json,
results/per_question_issues_v1.jsonl (750 rows),
results/stats_issues_v1.json; gates tests/test_stats_issues_gate.py +
tests/test_issues_eval_gate.py.

## Phase C (agentic retrieval) experiment — 2027-01-01

Frozen set: eval/questions_multihop60.jsonl (sha b22c8b4b...) — the 30 frozen
v1 multi-hop rows (q121-q150, verbatim) + 30 new multi-hop rows (q151-q180)
drafted from a seeded chunk-pair sample (seed 20270102), each row carrying two
reference subclaims. New rows: deterministic validation clean, blind-verified
30/30, blind re-answer pass 58/60 (2 adjudicated gold-valid exceptions: q143
frozen v1 inference hop; q175 blind answer incomplete). Pre-registered
protocol: docs/agentic_protocol_v1.md (caps 6 tool calls / 25K prompt tokens
per episode, $1.50 ceiling, H5/H6, seed 88).

Arms on the 60 multi-hop questions (deepseek-flash answerer + judge; hybrid
retriever as the search tool; oneshot reuses v1 judged rows for q121-q150):

| arm | correct | refused | tokens/correct | tool calls/ep | subclaim coverage |
|---|---:|---:|---:|---:|---:|
| oneshot (hybrid top-5) | 40/60 = 0.667 | 0.200 | 6,175 | 1.0 | 0.725 |
| decompose (static 2-3 subqueries) | 52/60 = 0.867 | 0.083 | 5,750 | 2.6 | 0.833 |
| tool-loop (model-driven, capped) | 54/60 = 0.900 | 0.000 | 9,969 | 2.05 | 0.842 |
| tool-loop on 30 traps | 29/30 refused | - | - | - | - |

- H5 tool-loop vs oneshot: delta +0.233, CI [+0.117, +0.350], p_exact 0.00052,
  p_holm 0.0010 (discordant 15-1) -> SUPPORTED.
- H6 tool-loop vs decompose: delta +0.033, CI [-0.050, +0.133], p_exact 0.727,
  p_holm 0.727 (discordant 5-3) -> NOT supported: the model-driven loop does
  not beat a cheap static 2-3-subquery split on this set.
- The loop costs ~1.6x oneshot tokens per correct answer; decompose is the
  cheapest (~0.93x oneshot).
- Blemishes reported as-is: 1/30 trap false confidence (q115 - the loop
  answered an unanswerable Service-endpoint question instead of refusing;
  all v1/v2 arms were 0/30); 1/60 malformed citation id (q134 cited
  `using-api/api-concepts#15` without the `reference/` prefix - a formatting
  slip on a chunk it had retrieved, not a fabricated source; zero fabricated
  sources). 63 refined queries across 60 episodes; every episode stayed under
  the caps.
- Spend $0.55 (ceiling $1.50).

Artifacts: results/agentic_v1.json, results/per_question_agentic_v1.jsonl
(210 rows, sha 731ace36..., gate tests/test_agentic_gate.py),
docs/agentic_protocol_v1.md; runs/agentic_*.jsonl local trajectories
(gitignored).

## Phase D (MCP server + agent-side ablation) — 2027-01-02

MCP server (src/retrieveval/mcp/, fastmcp): search_docs(query, k<=5) hybrid +
get_chunk(chunk_id); no answer() tool (API budget). Bearer keys
(RETRIEVEVAL_MCP_KEYS) via a TokenVerifier subclass, per-key token bucket
(429-shaped ToolError + retry-after), OTel GenAI-semconv JSON spans with a
custom gen_ai.cost.usd; full OAuth 2.1 out of scope. deploy/Dockerfile +
deploy/fly.toml (corpus + dense index built at image build). Not deployed to
a public URL (needs a hosting account); the HTTP transport is exercised by
the test suite (401 without bearer) and the ablation smoke.

Ablation (docs/mcp_ablation_protocol_v1.md, pre-registered; seed-88 sample of
60 scored v1 questions: 45 answerable + 15 multi-hop):

| arm | correct | refused | tool calls/ep | tokens/correct |
|---|---:|---:|---:|---:|
| no-tool (plain deepseek-flash) | 32/60 = 0.533 | 0.317 | 0 | 167 |
| mcp-tool (search_docs via the MCP server) | 59/60 = 0.983 | 0.000 | 1.87 | 8,320 |

- H7 mcp-tool vs no-tool: delta +0.450, CI [+0.317, +0.583], p_exact 1.1e-7
  (discordant 28-1) -> SUPPORTED. By slice: answerable 45/45 vs 27/45;
  multi-hop 14/15 vs 5/15.
- Zero hallucinated citations, zero refusals, one miss (q129).
- HTTP smoke: 10/10 questions answered over streamable HTTP with bearer auth
  (19 tool calls) - the deployed path works end to end.
- Spend $0.13 (ceiling $0.60).

Artifacts: results/agent_ablation_v1.json,
results/per_question_ablation_v1.jsonl (120 rows, sha 4e6afb9e..., gate
tests/test_ablation_gate.py).
