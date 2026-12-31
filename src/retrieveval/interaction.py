"""Corpus x system interaction table (the corpus-2 deliverable).

Pure functions over the tracked results files; the CLI wrapper lives in
scripts/interaction_table.py and runs at experiment end.
"""

from __future__ import annotations

SYSTEM_ORDER = ("dense", "bm25", "hybrid", "rerank", "scan-1m")


def _gen_fields(gen_sys: dict | None) -> dict:
    if not gen_sys:
        return {}
    return {
        key: gen_sys[key]
        for key in ("correct_rate", "false_confidence_rate")
        if gen_sys.get(key) is not None
    }


def build_interaction(benchmarks: dict, generations: dict, scans: dict) -> dict:
    """{corpus: {system: cell}} with recall@5 / correct / false-conf per cell."""
    table: dict = {}
    for corpus in benchmarks:
        bench = benchmarks.get(corpus) or {}
        gen = generations.get(corpus) or {}
        cells: dict = {}
        for system, bench_sys in bench.items():
            cell = {"recall@5": bench_sys["answerable"]["recall@5"]}
            cell.update(_gen_fields(gen.get(system)))
            cells[system] = cell
        scan = dict(scans.get(corpus) or {})
        scan.update(_gen_fields(gen.get("scan-1m")))
        if scan:
            cells["scan-1m"] = scan
        table[corpus] = cells
    return table


def render_markdown(table: dict) -> str:
    lines = [
        "| corpus | system | recall@5 | correct | false-conf | tokens/correct |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for corpus, cells in table.items():
        systems = [s for s in SYSTEM_ORDER if s in cells] + [
            s for s in cells if s not in SYSTEM_ORDER
        ]
        for system in systems:
            cell = cells[system]
            recall = cell.get("recall@5")
            correct = cell.get("correct_rate")
            false_conf = cell.get("false_confidence_rate")
            tokens = cell.get("tokens_per_correct")
            lines.append(
                f"| {corpus} | {system} "
                f"| {'-' if recall is None else f'{recall:.3f}'} "
                f"| {'-' if correct is None else f'{correct:.3f}'} "
                f"| {'-' if false_conf is None else f'{false_conf:.3f}'} "
                f"| {'-' if tokens is None else f'{tokens:,.0f}'} |"
            )
    return "\n".join(lines)
