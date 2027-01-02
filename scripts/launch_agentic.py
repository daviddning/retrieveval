"""Launch the Phase C agentic-retrieval experiment (docs/agentic_protocol_v1.md).

Idempotent, stage-skipping pipeline; relaunching never re-spends API calls:

  1. oneshot  : hybrid top-5 answers for the 60 frozen multi-hop questions
                (the original 30 reused from the v1 study's judged_hybrid-5
                rows; the 30 new ones answered + judged here)
  2. decompose: static subquery baseline on the 60
  3. tool-loop: model-driven retrieve loop on the 60
  4. traps    : the same loop on the 30 frozen traps (false-confidence check)
  5. coverage : subclaim coverage of each arm's retrieved passages
  6. stats    : pre-registered H5/H6 + results/agentic_v1.json + export

Run: uv run python scripts/launch_agentic.py
"""

from __future__ import annotations

import hashlib
import json

from retrieveval.agentic.decompose import run_decompose
from retrieveval.agentic.loop import MAX_PROMPT_TOKENS, MAX_TOOL_CALLS, run_episode
from retrieveval.agentic.metrics import summarize_arm
from retrieveval.agentic.verify import subclaim_coverage
from retrieveval.analysis import paired_arms
from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.generation import answerer
from retrieveval.generation import judge as judge_mod
from retrieveval.llm import chat
from retrieveval.paths import REPO_ROOT, RUNS_DIR
from retrieveval.stats import ALPHA, N_BOOT, SEED, holm
from retrieveval.systems import build_retriever

EVAL_FILE = REPO_ROOT / "eval" / "questions_multihop60.jsonl"
V1_EVAL = REPO_ROOT / "eval" / "questions.jsonl"
RESULTS = REPO_ROOT / "results"
EXPORT = RESULTS / "per_question_agentic_v1.jsonl"
RESULTS_FILE = RESULTS / "agentic_v1.json"
CEILING_USD = 1.50
MISS_PER_MTOK, HIT_PER_MTOK, OUT_PER_MTOK = 0.15, 0.003, 0.60

ARM_FILES = {
    "agentic-oneshot": "agentic_oneshot.jsonl",
    "agentic-decompose": "agentic_decompose.jsonl",
    "agentic-tool-loop": "agentic_tool-loop.jsonl",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_jsonl(path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )


def usage_usd(usage: dict) -> float:
    inner = (usage or {}).get("usage") or {}
    if not inner:
        return 0.0
    miss = inner.get("prompt_cache_miss_tokens", inner.get("prompt_tokens", 0))
    return (
        miss / 1e6 * MISS_PER_MTOK
        + inner.get("prompt_cache_hit_tokens", 0) / 1e6 * HIT_PER_MTOK
        + inner.get("completion_tokens", 0) / 1e6 * OUT_PER_MTOK
    )


def spent_usd() -> float:
    total = 0.0
    for path in RUNS_DIR.glob("agentic_*.jsonl"):
        for row in load_jsonl(path):
            total += usage_usd(row.get("usage")) + usage_usd(row.get("judge_usage"))
    cov = RUNS_DIR / "agentic_coverage.json"
    if cov.exists():
        data = json.loads(cov.read_text(encoding="utf-8"))
        for per_q in data.values():
            for item in per_q.values():
                for verdict in item.get("verdicts", []):
                    total += usage_usd(verdict.get("usage"))
    return total


def check_ceiling(stage: str) -> bool:
    spent = spent_usd()
    log(f"[budget] before {stage}: spent ~${spent:.2f} of ${CEILING_USD:.2f} ceiling")
    if spent >= CEILING_USD:
        log(f"BUDGET CEILING REACHED before {stage} - stopping.")
        return False
    return True


def judge_answer(question: dict, row: dict, chunks_by_id: dict) -> tuple[dict, dict]:
    """Same judge rubric as the v1/v2 studies; refusals get a mechanical verdict."""
    if row.get("refused"):
        return judge_mod.mechanical_verdict(question), {}
    usage: dict = {}
    messages = judge_mod.build_judge_messages(row, question, chunks_by_id)
    verdict = judge_mod.parse_verdict(chat(messages, json_mode=True, usage_out=usage))
    return verdict, usage


def main() -> int:
    if not EVAL_FILE.exists():
        log("frozen multihop60 eval missing")
        return 2
    paths = corpus_paths("docs")
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    mh = load_jsonl(EVAL_FILE)
    traps = [q for q in load_jsonl(V1_EVAL) if q["slice"] == "trap"]
    retriever = build_retriever("hybrid", chunks, dense_index=paths["dense_index"])
    log(f"eval {len(mh)} multi-hop rows, {len(traps)} traps")

    # stage 1: oneshot (hybrid top-5)
    oneshot_path = RUNS_DIR / "agentic_oneshot.jsonl"
    if not oneshot_path.exists():
        v1_judged = {r["id"]: r for r in load_jsonl(RUNS_DIR / "judged_hybrid-5.jsonl")}
        rows = []
        for q in mh:
            if int(q["id"][1:]) <= 150 and q["id"] in v1_judged:
                base = v1_judged[q["id"]]
                rows.append(
                    {
                        **base,
                        "arm": "agentic-oneshot",
                        "tool_calls": 1,
                        "queries": [],
                        "hallucinated_citations": [],
                        "source": "v1-study",
                    }
                )
                continue
            hits = [h.chunk_id for h in retriever.search(q["question"], 5)]
            shown = [by_id[cid] for cid in hits if cid in by_id]
            ans = answerer.answer_question(q["question"], shown)
            row = {
                "id": q["id"],
                "slice": "multi_hop",
                "arm": "agentic-oneshot",
                "source": "run",
                "tool_calls": 1,
                "queries": [],
                "hallucinated_citations": [],
                "answer": ans["answer"],
                "cited_ids": ans["cited_ids"],
                "refused": ans["refused"],
                "retrieved_ids": [c["id"] for c in shown],
                "usage": ans["usage"],
            }
            row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
            rows.append(row)
            log(f"  oneshot {q['id']}")
        write_jsonl(oneshot_path, rows)
        log(f"wrote {oneshot_path} ({len(rows)} rows)")

    # stage 2: decompose
    decomp_path = RUNS_DIR / "agentic_decompose.jsonl"
    if not decomp_path.exists():
        if not check_ceiling("decompose"):
            return 1
        rows = []
        for i, q in enumerate(mh, 1):
            res = run_decompose(q["question"], retriever, by_id)
            row = {"id": q["id"], "slice": "multi_hop", "arm": "agentic-decompose", **res}
            row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
            rows.append(row)
            if i % 10 == 0:
                log(f"  decompose {i}/{len(mh)}")
        write_jsonl(decomp_path, rows)
        log(f"wrote {decomp_path}")

    # stage 3: tool-loop
    loop_path = RUNS_DIR / "agentic_tool-loop.jsonl"
    if not loop_path.exists():
        if not check_ceiling("tool-loop"):
            return 1
        rows = []
        for i, q in enumerate(mh, 1):
            res = run_episode(q["question"], retriever, by_id)
            row = {"id": q["id"], "slice": "multi_hop", "arm": "agentic-tool-loop", **res}
            row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
            rows.append(row)
            if i % 10 == 0:
                log(f"  tool-loop {i}/{len(mh)}")
        write_jsonl(loop_path, rows)
        log(f"wrote {loop_path}")

    # stage 4: trap episodes with the same loop
    traps_path = RUNS_DIR / "agentic_tool-loop-traps.jsonl"
    if not traps_path.exists():
        if not check_ceiling("tool-loop-traps"):
            return 1
        rows = []
        for i, q in enumerate(traps, 1):
            res = run_episode(q["question"], retriever, by_id)
            row = {"id": q["id"], "slice": "trap", "arm": "agentic-tool-loop", **res}
            row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
            rows.append(row)
            if i % 10 == 0:
                log(f"  trap-loops {i}/{len(traps)}")
        write_jsonl(traps_path, rows)
        log(f"wrote {traps_path}")

    # stage 5: subclaim coverage of each arm's retrieved passages
    cov_path = RUNS_DIR / "agentic_coverage.json"
    if not cov_path.exists():
        if not check_ceiling("coverage"):
            return 1
        cov: dict = {}
        for arm, fname in ARM_FILES.items():
            rows_by_id = {r["id"]: r for r in load_jsonl(RUNS_DIR / fname)}
            per_q: dict = {}
            for i, q in enumerate(mh, 1):
                r = rows_by_id[q["id"]]
                shown = [by_id[c] for c in r["retrieved_ids"] if c in by_id]
                per_q[q["id"]] = subclaim_coverage(q, shown)
                if i % 20 == 0:
                    log(f"  coverage {arm} {i}/{len(mh)}")
            cov[arm] = per_q
        cov_path.write_text(json.dumps(cov, indent=1) + "\n", encoding="utf-8", newline="\n")
        log(f"wrote {cov_path}")

    # stage 6: export + stats + results
    arms_rows = {arm: load_jsonl(RUNS_DIR / fname) for arm, fname in ARM_FILES.items()}
    trap_rows = load_jsonl(traps_path)
    export: list[dict] = []
    for arm, rows in arms_rows.items():
        for r in rows:
            totals = (r.get("usage") or {}).get("usage") or {}
            export.append(
                {
                    "arm": arm,
                    "id": r["id"],
                    "slice": r["slice"],
                    "correct": r["verdict"].get("correct") is True,
                    "refused": r["verdict"].get("refused") is True,
                    "tool_calls": r.get("tool_calls", 0),
                    "prompt_tokens": totals.get("prompt_tokens", 0),
                    "completion_tokens": totals.get("completion_tokens", 0),
                    "hallucinated": len(r.get("hallucinated_citations") or []),
                }
            )
    for r in trap_rows:
        totals = (r.get("usage") or {}).get("usage") or {}
        export.append(
            {
                "arm": "agentic-tool-loop-traps",
                "id": r["id"],
                "slice": "trap",
                "correct": None,
                "refused": r["verdict"].get("refused") is True,
                "tool_calls": r.get("tool_calls", 0),
                "prompt_tokens": totals.get("prompt_tokens", 0),
                "completion_tokens": totals.get("completion_tokens", 0),
                "hallucinated": len(r.get("hallucinated_citations") or []),
            }
        )
    export.sort(key=lambda r: (r["arm"], r["id"]))
    write_jsonl(EXPORT, export)

    h5 = paired_arms("agentic-tool-loop", "agentic-oneshot", export)
    h6 = paired_arms("agentic-tool-loop", "agentic-decompose", export)
    available = [h for h in (h5, h6) if "p_exact" in h]
    for h, p in zip(available, holm([h["p_exact"] for h in available])):
        h["p_holm"] = p
    for h in (h5, h6):
        if "boot" not in h:
            continue
        boot = h["boot"]
        h["ci_excludes_zero"] = not (boot["ci_low"] <= 0 <= boot["ci_high"])
        h["supported"] = h["p_holm"] < ALPHA and h["ci_excludes_zero"]

    cov = json.loads(cov_path.read_text(encoding="utf-8"))
    coverage = {
        arm: sum(q["rate"] for q in per_q.values()) / len(per_q) for arm, per_q in cov.items()
    }
    arms_summary = {arm: summarize_arm(rows) for arm, rows in arms_rows.items()}
    arms_summary["agentic-tool-loop-traps"] = summarize_arm(trap_rows)

    results = {
        "protocol": "docs/agentic_protocol_v1.md",
        "eval_file": "eval/questions_multihop60.jsonl",
        "eval_sha256": hashlib.sha256(EVAL_FILE.read_bytes()).hexdigest(),
        "caps": {"max_tool_calls": MAX_TOOL_CALLS, "max_prompt_tokens": MAX_PROMPT_TOKENS},
        "seed": SEED,
        "n_boot": N_BOOT,
        "alpha": ALPHA,
        "arms": arms_summary,
        "subclaim_coverage": coverage,
        "hypotheses": {"H5": h5, "H6": h6},
        "spend_estimate_usd": round(spent_usd(), 2),
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, h in results["hypotheses"].items():
        boot = h.get("boot")
        if boot:
            log(
                f"{name}: {' vs '.join(h['arms'])} n={h['n_shared']} delta={boot['delta']:+.4f} "
                f"CI=[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}] p_exact={h['p_exact']:.4f} "
                f"p_holm={h['p_holm']:.4f} supported={h['supported']}"
            )
    for arm, s in arms_summary.items():
        log(
            f"{arm}: n={s['n']} correct={s['correct_rate']:.3f} refused={s['refused_rate']:.3f} "
            f"calls={s['tool_calls_mean']:.1f} tokens/correct={s['tokens_per_correct']} "
            f"halluc={s['hallucinated_citations']}"
        )
    log(f"spend ~${results['spend_estimate_usd']} (ceiling ${CEILING_USD})")
    log(f"wrote {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
