"""Generation evaluation CLI: answer -> judge -> report.

python -m retrieveval.generation answer --system hybrid
python -m retrieveval.generation judge --system hybrid
python -m retrieveval.generation report
python -m retrieveval.generation answer --system random-128k
python -m retrieveval.generation answer --system hybrid --k 200 --name hybrid-k200
python -m retrieveval.generation answer --system scan-1m
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from ..corpus import corpus_paths, load_chunks
from ..evaluation.runner import load_questions
from ..llm import chat
from ..longcontext import chunks_tokens, corpus_parts, gold_included, oracle_pile, random_pile
from ..paths import RUNS_DIR
from ..systems import SYSTEM_NAMES, build_retriever
from . import answerer
from . import judge as judge_mod

# ---------------------------------------------------------------------------
# Long-context arms (pre-registered protocol + v2.1 amendments in
# docs/project-log.md). Budgets are ESTIMATED tokens; seeds are fixed.
# ---------------------------------------------------------------------------

RANDOM_BUDGETS = {
    "random-32k": 32_000,
    "random-128k": 128_000,
    "random-512k": 512_000,
    "random-1m": 1_000_000,
}
ORACLE_BUDGETS = {"oracle-5k": 5_000, "oracle-1m": 1_000_000}
SCAN_PART_BUDGET = 950_000
# Issues text tokenizes denser than docs prose: one 950K-estimated issues part
# measured 1,150,217 real prompt tokens (~1.21x the chars/4 estimate) and
# tripped the 1,048,576 window. 750K estimated keeps even log-heavy parts
# under the window with wide headroom (12 parts for the ~8.7M-token corpus).
ISSUES_SCAN_PART_BUDGET = 750_000
SCAN_BATCH_SIZE = 30
LONGCTX_NAMES = (*RANDOM_BUDGETS, *ORACLE_BUDGETS, "scan-1m")
ORACLE_POSITIONS = ("start", "middle", "end")


def arm_seed(arm: str, extra: str = "") -> str:
    return f"{arm}-20261226{extra}"


def merge_usage(items: list[dict]) -> dict:
    total: dict = {}
    served = ""
    provider = ""
    for it in items:
        for k, v in (it.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0) + v
        served = served or it.get("served_model", "")
        provider = provider or it.get("provider", "")
    return {"usage": total, "served_model": served, "provider": provider}


def answers_path(name: str):
    return RUNS_DIR / f"answers_{name}.jsonl"


def judged_path(name: str):
    return RUNS_DIR / f"judged_{name}.jsonl"


def _sample_per_slice(questions: list[dict], n: int) -> list[dict]:
    """Deterministically keep the FIRST n questions of each slice, file order."""
    buckets: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        buckets[q["slice"]].append(q)
    wanted = {
        q["id"] for sl in ("answerable", "multi_hop", "trap") for q in buckets.get(sl, [])[:n]
    }
    return [q for q in questions if q["id"] in wanted]


def _scan_rows(args: argparse.Namespace, label: str, chunks, by_id, questions) -> list[dict]:
    seed = arm_seed("scan-1m")
    budget = ISSUES_SCAN_PART_BUDGET if args.corpus == "issues" else SCAN_PART_BUDGET
    parts = corpus_parts(chunks, budget)
    part_tokens = [chunks_tokens(p) for p in parts]
    print(f"arm scan-1m: seed {seed}, {len(questions)} questions")
    print(f"  {len(parts)} parts, tokens: {part_tokens}, batch size {SCAN_BATCH_SIZE}")

    valid = {c["id"] for p in parts for c in p}
    per_q: dict[str, list[dict]] = defaultdict(list)
    map_usages: list[dict] = []
    fallback_batches = 0
    prepared = [
        (pi, part, questions[i : i + SCAN_BATCH_SIZE])
        for pi, part in enumerate(parts)
        for i in range(0, len(questions), SCAN_BATCH_SIZE)
    ]

    def work(item):
        pi, part, batch = item
        res = answerer.answer_batch([(q["id"], q["question"]) for q in batch], part)
        return pi, part, batch, res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (pi, part, batch, res) in enumerate(pool.map(work, prepared), 1):
            if res is None:
                # reply did not split cleanly -> per-question fallback
                fallback_batches += 1
                for q in batch:
                    r = answerer.answer_question(q["question"], part)
                    map_usages.append(r["usage"])
                    per_q[q["id"]].append(
                        {"part": pi, "refused": r["refused"], "answer": r["answer"]}
                    )
            else:
                answers, usage = res
                map_usages.append(usage)
                for q in batch:
                    a = answers[q["id"]]
                    per_q[q["id"]].append(
                        {"part": pi, "refused": a["refused"], "answer": a["answer"]}
                    )
            if i % 10 == 0:
                print(f"  mapped {i}/{len(prepared)} part-batches", flush=True)

    rows: list[dict] = []
    reduce_usages: list[dict] = []
    for q in questions:
        parts_res = sorted(per_q.get(q["id"], []), key=lambda r: r["part"])
        final = answerer.scan_finalize(q["question"], parts_res, valid)
        if final["usage"]:
            reduce_usages.append(final["usage"])
        rows.append(
            {
                "id": q["id"],
                "system": label,
                "slice": q["slice"],
                "retrieved_ids": [],
                "judge_ids": final["cited_ids"],
                **final,
                "arm": "scan-1m",
                "seed": seed,
                "n_parts": len(parts),
                "part_tokens": part_tokens,
                "per_part": [
                    {"part": r["part"], "refused": r["refused"], "answer": r["answer"]}
                    for r in parts_res
                ],
                "gold": {"gold_present": True},
            }
        )

    meta = {
        "arm": "scan-1m",
        "seed": seed,
        "n_parts": len(parts),
        "part_tokens": part_tokens,
        "n_map_batches": len(prepared),
        "fallback_batches": fallback_batches,
        "n_questions": len(questions),
        "map_usage_total": merge_usage(map_usages),
        "reduce_usage_total": merge_usage(reduce_usages),
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RUNS_DIR / f"meta_{label}.json"
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    print("wrote", meta_path)
    print(
        f"  map batches: {len(prepared)} ({fallback_batches} fallback), reduce calls: {len(reduce_usages)}"
    )
    return rows


def _answer_longctx(args: argparse.Namespace, label: str, chunks, by_id, questions) -> list[dict]:
    arm = args.system
    seed = arm_seed(arm)
    print(f"arm {arm}: seed {seed}, {len(questions)} questions")

    if arm in RANDOM_BUDGETS:
        budget = RANDOM_BUDGETS[arm]
        pile = random_pile(chunks, budget, seed)
        pile_ids = {c["id"] for c in pile}
        pile_tokens = chunks_tokens(pile)
        print(f"  pile: {len(pile)} chunks, ~{pile_tokens} tokens")
        prepared = [(q, pile) for q in questions]

        def work(pair):
            q, pile = pair
            res = answerer.answer_question(q["question"], pile)
            return {
                "id": q["id"],
                "system": label,
                "slice": q["slice"],
                "retrieved_ids": [],
                "judge_ids": res["cited_ids"],
                **res,
                "arm": arm,
                "seed": seed,
                "budget": budget,
                "pile_tokens": pile_tokens,
                "gold": gold_included(q, pile_ids),
            }

    else:  # oracle arms: answerable + multi-hop only (traps have no needle)
        budget = ORACLE_BUDGETS[arm]
        questions = [q for q in questions if q.get("answerable")]
        prepared = []
        for i, q in enumerate(questions):
            position = ORACLE_POSITIONS[i % len(ORACLE_POSITIONS)]
            qseed = arm_seed(arm, q["id"])
            pile, depth = oracle_pile(chunks, by_id, q, budget, position, qseed)
            prepared.append((q, pile, position, depth, qseed))
        print(f"  {len(prepared)} answerable questions, positions rotate {ORACLE_POSITIONS}")

        def work(pair):
            q, pile, position, depth, qseed = pair
            res = answerer.answer_question(q["question"], pile)
            return {
                "id": q["id"],
                "system": label,
                "slice": q["slice"],
                "retrieved_ids": [],
                "judge_ids": res["cited_ids"],
                **res,
                "arm": arm,
                "seed": qseed,
                "budget": budget,
                "pile_tokens": chunks_tokens(pile),
                "position": position,
                "depth": round(depth, 3),
                "gold": gold_included(q, {c["id"] for c in pile}),
            }

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, prepared), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"  answered {i}/{len(prepared)}", flush=True)
    return rows


def cmd_answer(args: argparse.Namespace) -> int:
    paths = corpus_paths(args.corpus)
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    questions = load_questions(paths["questions"])
    if args.limit:
        questions = questions[: args.limit]
    if args.sample_per_slice:
        questions = _sample_per_slice(questions, args.sample_per_slice)
        print(f"sampled first {args.sample_per_slice} per slice -> {len(questions)} questions")

    label = args.name or args.system

    if args.system == "scan-1m":
        rows = _scan_rows(args, label, chunks, by_id, questions)
    elif args.system in LONGCTX_NAMES:
        rows = _answer_longctx(args, label, chunks, by_id, questions)
    else:
        retriever = build_retriever(args.system, chunks, dense_index=paths["dense_index"])
        prepared = [
            (q, [h.chunk_id for h in retriever.search(q["question"], args.k)]) for q in questions
        ]
        print(f"retrieved top-{args.k} for {len(prepared)} questions ({args.system})")

        def work(pair):
            q, ids = pair
            texts = [by_id[i] for i in ids if i in by_id]
            res = answerer.answer_question(q["question"], texts)
            return {
                "id": q["id"],
                "system": label,
                "slice": q["slice"],
                "retrieved_ids": ids,
                **res,
            }

        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(work, prepared), 1):
                rows.append(row)
                if i % 20 == 0:
                    print(f"  answered {i}/{len(prepared)}", flush=True)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with answers_path(label).open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", answers_path(label))
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    paths = corpus_paths(args.corpus)
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    qmap = {q["id"]: q for q in load_questions(paths["questions"])}

    label = args.name or args.system
    with answers_path(label).open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    def work(row):
        if row.get("refused"):
            # verbatim refusal: mechanical verdict per the documented rubric
            return {**row, "judge_usage": {}, "verdict": judge_mod.mechanical_verdict(row)}
        q = qmap[row["id"]]
        msgs = judge_mod.build_judge_messages(row, q, by_id)
        usage: dict = {}
        raw = chat(msgs, json_mode=True, max_tokens=2000, usage_out=usage)
        verdict = judge_mod.parse_verdict(raw)
        if verdict.get("_parse_error"):
            raise RuntimeError(f"judge reply for {row['id']} did not parse as JSON: {raw[:200]!r}")
        return {**row, "judge_usage": usage, "verdict": verdict}

    judged = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, rows), 1):
            judged.append(row)
            if i % 20 == 0:
                print(f"  judged {i}/{len(rows)}", flush=True)

    with judged_path(label).open("w", encoding="utf-8", newline="\n") as fh:
        for r in judged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", judged_path(label))

    s = judge_mod.summarize_rows(judged)
    print(
        f"{label}: n={s['n_answerable']} correct={s['correct_rate']:.3f} "
        f"faithful={s['faithful_rate']:.3f} citation_ok={s['citation_ok_rate']:.3f} "
        f"refused(ans)={s['refused_rate']:.3f} traps={s['n_traps']} "
        f"false_conf={s['false_confidence_rate']:.3f}"
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(
        f"{'system':16s} {'n':>4s} {'correct':>8s} {'faithful':>9s} {'citation':>9s} "
        f"{'refused':>8s} {'traps':>5s} {'false_conf':>10s}"
    )
    for path in sorted(RUNS_DIR.glob("judged_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        s = judge_mod.summarize_rows(rows)
        label = path.stem[len("judged_") :]
        print(
            f"{label:16s} {s['n_answerable']:4d} {s['correct_rate']:8.3f} {s['faithful_rate']:9.3f} "
            f"{s['citation_ok_rate']:9.3f} {s['refused_rate']:8.3f} {s['n_traps']:5d} "
            f"{s['false_confidence_rate']:10.3f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieveval.generation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("answer")
    p.add_argument("--system", choices=[*SYSTEM_NAMES, *LONGCTX_NAMES], required=True)
    p.add_argument("--name", default=None, help="output label (defaults to --system)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sample-per-slice", type=int, default=None)
    p.add_argument("--corpus", default="docs", choices=["docs", "issues"])
    p.set_defaults(func=cmd_answer)

    p = sub.add_parser("judge")
    p.add_argument("--system", choices=[*SYSTEM_NAMES, *LONGCTX_NAMES], required=True)
    p.add_argument("--name", default=None, help="output label (defaults to --system)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--corpus", default="docs", choices=["docs", "issues"])
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
