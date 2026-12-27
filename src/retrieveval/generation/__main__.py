"""Generation evaluation CLI: answer -> judge -> report.

python -m retrieveval.generation answer --system hybrid
python -m retrieveval.generation judge --system hybrid
python -m retrieveval.generation report
python -m retrieveval.generation answer --system random-128k          # long-context arm
python -m retrieveval.generation answer --system hybrid --k 200 --name hybrid-k200
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from ..corpus import load_chunks
from ..evaluation.runner import load_questions
from ..llm import chat
from ..longcontext import chunks_tokens, corpus_parts, gold_included, oracle_pile, random_pile
from ..paths import RUNS_DIR
from ..systems import SYSTEM_NAMES, build_retriever
from . import answerer
from . import judge as judge_mod

# ---------------------------------------------------------------------------
# Long-context arms (pre-registered protocol in docs/project-log.md).
# Budgets are ESTIMATED tokens (chars/CHARS_PER_TOKEN); seeds are fixed.
# ---------------------------------------------------------------------------

RANDOM_BUDGETS = {
    "random-32k": 32_000,
    "random-128k": 128_000,
    "random-512k": 512_000,
    "random-1m": 1_000_000,
}
ORACLE_BUDGETS = {"oracle-5k": 5_000, "oracle-1m": 1_000_000}
SCAN_PART_BUDGET = 950_000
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


def _answer_longctx(args: argparse.Namespace, label: str, chunks, by_id, questions) -> list[dict]:
    arm = args.system
    seed = arm_seed(arm)
    print(f"arm {arm}: seed {seed}, {len(questions)} questions")

    if arm == "scan-1m":
        parts = corpus_parts(chunks, SCAN_PART_BUDGET)
        part_tokens = [chunks_tokens(p) for p in parts]
        print(f"  {len(parts)} parts, tokens: {part_tokens}")
        prepared = [(q, parts) for q in questions]

        def work(pair):
            q, pts = pair
            per_part = []
            usages = []
            for pi, part in enumerate(pts):
                res = answerer.answer_question(q["question"], part)
                usages.append(res["usage"])
                per_part.append({"part": pi, "refused": res["refused"], "answer": res["answer"]})
            valid = {c["id"] for pt in pts for c in pt}
            red = answerer.reduce_answers(q["question"], [p["answer"] for p in per_part], valid)
            usages.append(red["usage"])
            return {
                "id": q["id"],
                "system": label,
                "slice": q["slice"],
                "retrieved_ids": [],
                "judge_ids": red["cited_ids"],
                **red,
                "arm": arm,
                "seed": seed,
                "n_parts": len(pts),
                "part_tokens": part_tokens,
                "per_part": per_part,
                "gold": {"gold_present": True},
                "usage": merge_usage(usages),
            }

    elif arm in RANDOM_BUDGETS:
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
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]

    label = args.name or args.system

    if args.system in LONGCTX_NAMES:
        rows = _answer_longctx(args, label, chunks, by_id, questions)
    else:
        retriever = build_retriever(args.system, chunks)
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
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    qmap = {q["id"]: q for q in load_questions()}

    label = args.name or args.system
    with answers_path(label).open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    def work(row):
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
    p.set_defaults(func=cmd_answer)

    p = sub.add_parser("judge")
    p.add_argument("--system", choices=[*SYSTEM_NAMES, *LONGCTX_NAMES], required=True)
    p.add_argument("--name", default=None, help="output label (defaults to --system)")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
