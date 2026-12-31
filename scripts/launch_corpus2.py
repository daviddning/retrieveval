"""Launch the corpus-2 (k8s issues) experiment.

Single-process, idempotent pipeline: verify frozen questions + indexes ->
retrieval benchmark (4 systems, free) -> answer + judge the 4 systems ->
whole-corpus scan arm -> summaries -> interaction table. Skips any stage
whose artifact already exists, so relaunching never double-spends calls.

Run: uv run python scripts/launch_corpus2.py
Exit codes: 0 done / 1 step failure / 2 precondition failure.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
RESULTS = REPO / "results"

G = [sys.executable, "-m", "retrieveval.generation"]
SYSTEMS = ("bm25", "dense", "hybrid", "rerank")
SCAN = "scan-1m"


def log(msg: str) -> None:
    print(msg, flush=True)


def run(*args: str) -> None:
    log(f"$ {' '.join(args)}")
    if subprocess.run(args, cwd=REPO, check=False).returncode != 0:
        log(f"STEP FAILED: {' '.join(args)} - stopping chain.")
        sys.exit(1)


def answered(name: str) -> bool:
    return (RUNS / f"answers_{name}.jsonl").exists()


def judged(name: str) -> bool:
    return (RUNS / f"judged_{name}.jsonl").exists()


def meta_usage() -> dict:
    """Scan map-batch usage lives in a sidecar (same source as analyze_longcontext)."""
    path = RUNS / "meta_issues-scan-1m.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("map_usage_total") or {}


def main() -> int:
    from retrieveval.analysis import summarize_arm
    from retrieveval.corpus import corpus_paths, load_chunks
    from retrieveval.evaluation import runner
    from retrieveval.generation import judge as judge_mod
    from retrieveval.systems import build_retriever

    paths = corpus_paths("issues")
    if not paths["chunks"].exists():
        log("issues chunks missing: run the issues fetch + chunk ingest first")
        return 2
    if not paths["questions"].exists():
        log("frozen questions missing: finish the audit and freeze (audit_questions --apply)")
        return 2

    # stage 0: dense index (free, CPU-only)
    if not paths["dense_index"].exists():
        run(sys.executable, "-m", "retrieveval.retrieval", "dense", "--corpus", "issues", "--build")

    # stage 1: retrieval benchmark, 4 systems (free)
    bench_path = RESULTS / "benchmark_issues_v1.json"
    if not bench_path.exists():
        chunks = load_chunks(paths["chunks"])
        questions = runner.load_questions(paths["questions"])
        systems = {}
        for name in SYSTEMS:
            retriever = build_retriever(name, chunks, dense_index=paths["dense_index"])
            summary = runner.summarize(runner.score(retriever, questions))
            systems[name] = {
                "overall": summary["overall"],
                "answerable": summary["by_slice"].get("answerable", {}),
                "multi_hop": summary["by_slice"].get("multi_hop", {}),
                "by_doc_type": summary["by_doc_type"],
            }
            log(f"retrieval metrics: {name} done")
        scored = sum(1 for q in questions if q.get("answerable") and q.get("relevant_chunk_ids"))
        bench_path.write_text(
            json.dumps(
                {
                    "eval_file": "eval/questions_issues.jsonl",
                    "eval_sha256": hashlib.sha256(paths["questions"].read_bytes()).hexdigest(),
                    "scored_questions": scored,
                    "scored_note": "90 answerable + 30 multi-hop; traps are not scored by "
                    "retrieval metrics (need generation)",
                    "systems": systems,
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        log(f"wrote {bench_path}")

    # stage 2: answer + judge, 4 retrieval systems (API spend)
    for name in SYSTEMS:
        label = f"issues-{name}"
        if not answered(label):
            run(*G, "answer", "--corpus", "issues", "--system", name, "--name", label)
        if not judged(label):
            run(*G, "judge", "--corpus", "issues", "--system", name, "--name", label)

    # stage 3: whole-corpus scan arm (API spend)
    if not answered("issues-scan-1m"):
        run(*G, "answer", "--corpus", "issues", "--system", SCAN, "--name", "issues-scan-1m")
    if not judged("issues-scan-1m"):
        run(*G, "judge", "--corpus", "issues", "--system", SCAN, "--name", "issues-scan-1m")

    # stage 4: generation summary
    gen_path = RESULTS / "generation_issues_v1.json"
    if not gen_path.exists():
        systems = {}
        for name in (*SYSTEMS, SCAN):
            text = (RUNS / f"judged_issues-{name}.jsonl").read_text(encoding="utf-8")
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            s = judge_mod.summarize_rows(rows)
            systems[name] = {
                key: s[key]
                for key in (
                    "n_answerable",
                    "correct_rate",
                    "faithful_rate",
                    "citation_ok_rate",
                    "refused_rate",
                    "n_traps",
                    "false_confidence_rate",
                )
            }
        gen_path.write_text(
            json.dumps(
                {
                    "eval_file": "eval/questions_issues.jsonl",
                    "eval_sha256": hashlib.sha256(paths["questions"].read_bytes()).hexdigest(),
                    "answerer_model": "deepseek-flash",
                    "judge_model": "deepseek-flash",
                    "k_passages": 5,
                    "systems": systems,
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        log(f"wrote {gen_path}")

    # stage 4b: scan token/cost summary
    scan_path = RESULTS / "scan_issues_v1.json"
    if not scan_path.exists():
        text = (RUNS / "judged_issues-scan-1m.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        scan_path.write_text(
            json.dumps(summarize_arm(rows, extra_usage=meta_usage()), indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        log(f"wrote {scan_path}")

    # stage 5: interaction table
    run(sys.executable, str(REPO / "scripts" / "interaction_table.py"))
    log("corpus-2 experiment complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
