"""Validator tests: the pre-freeze checks from the labeling protocol."""

from retrieveval.questions import (
    absence_flags,
    duplicate_pairs,
    leak_flags,
    longest_common_run,
    schema_errors,
)

CHUNKS = [
    {
        "id": "issues/1#0",
        "doc": "issues/1",
        "text": "the kubelet refuses to start when the flag is invalid",
    },
    {"id": "issues/1#1", "doc": "issues/1", "text": "a follow-up note in the same thread"},
    {
        "id": "issues/2#0",
        "doc": "issues/2",
        "text": "the scheduler logs a different message about backoff",
    },
]
VALID_IDS = {c["id"] for c in CHUNKS}


def _row(
    id="q001",
    slice="answerable",
    question="What does the kubelet do with an invalid flag?",
    gold=None,
    chunks=("issues/1#0",),
    answerable=True,
    check_term=None,
    **kw,
):
    row = {
        "id": id,
        "slice": slice,
        "question": question,
        "answerable": answerable,
        "relevant_chunk_ids": list(chunks) if chunks is not None else [],
    }
    if slice == "trap":
        row["gold_answer"] = None
        row["trap_type"] = kw.get("trap_type", "other_tool")
        row["absence_check"] = {"term": check_term or "notaword", "hits": 0}
    else:
        row["gold_answer"] = kw.get("gold_answer", "It refuses to start.")
    return row


def test_longest_common_run():
    assert longest_common_run(["a", "b", "c", "d"], ["x", "b", "c", "d", "y"]) == 3
    assert longest_common_run(["a", "b"], ["b", "a"]) == 1
    assert longest_common_run(["a", "b"], ["x", "y"]) == 0


def test_schema_errors_clean_rows():
    rows = [_row(), _row(id="q002", slice="multi_hop", chunks=("issues/1#0", "issues/2#0"))]
    assert (
        schema_errors(rows, VALID_IDS, expected={"answerable": 1, "multi_hop": 1, "trap": 0}) == []
    )


def test_schema_errors_catches_bad_rows():
    bad = [
        _row(chunks=("issues/999#0",)),  # unknown chunk id
        _row(id="q003", answerable=False),  # answerable slice must be answerable
        _row(id="q004", chunks=None),  # answerable needs gold chunks
        {**_row(id="q005"), "question": None},  # missing question text
    ]
    errors = schema_errors(bad, VALID_IDS, expected={"answerable": 4, "multi_hop": 0, "trap": 0})
    assert len(errors) == 4


def test_schema_errors_trap_rules():
    bad = [
        _row(id="q006", slice="trap", answerable=False, chunks=("issues/1#0",)),  # trap with gold
        _row(id="q007", slice="trap", answerable=True, chunks=None),  # trap must be unanswerable
    ]
    errors = schema_errors(bad, VALID_IDS, expected={"answerable": 0, "multi_hop": 0, "trap": 2})
    assert len(errors) == 2


def test_multi_hop_needs_two_distinct_threads():
    bad = [_row(id="q008", slice="multi_hop", chunks=("issues/1#0", "issues/1#1"))]
    errors = schema_errors(bad, VALID_IDS, expected={"answerable": 0, "multi_hop": 1, "trap": 0})
    assert len(errors) == 1
    ok = [_row(id="q009", slice="multi_hop", chunks=("issues/1#0", "issues/2#0"))]
    assert schema_errors(ok, VALID_IDS, expected={"answerable": 0, "multi_hop": 1, "trap": 0}) == []


def test_leak_flags_long_copies():
    chunk_text = "the kubelet refuses to start when the cgroup driver is misconfigured on the node"
    by_id = {"issues/1#0": {"text": chunk_text}}
    leaking = _row(
        question="Why does the kubelet refuse to start when the cgroup driver is misconfigured?"
    )
    clean = _row(question="What happens to the node agent if the driver config is wrong?")
    assert leak_flags([clean], by_id) == []
    assert len(leak_flags([leaking], by_id)) == 1


def test_duplicate_pairs_flags_near_identical():
    a = _row(id="q010", question="How do I restart the kubelet after changing the config file?")
    b = _row(
        id="q011", question="How do I restart the kubelet after changing the config file again?"
    )
    c = _row(id="q012", question="Which component assigns pods to nodes during scheduling?")
    assert duplicate_pairs([a, c]) == []
    pairs = duplicate_pairs([a, b])
    assert len(pairs) == 1 and "q010" in pairs[0] and "q011" in pairs[0]


def test_absence_flags_traps_whose_term_exists():
    rows = [
        _row(id="q013", slice="trap", answerable=False, chunks=None, check_term="scheduler"),
        _row(id="q014", slice="trap", answerable=False, chunks=None, check_term="notaword"),
    ]
    flags = absence_flags(rows, CHUNKS)
    assert len(flags) == 1 and "q013" in flags[0]


def test_trap_without_absence_check_is_a_schema_error():
    row = _row(id="q015", slice="trap", answerable=False, chunks=None)
    del row["absence_check"]
    errors = schema_errors([row], VALID_IDS, expected={"answerable": 0, "multi_hop": 0, "trap": 1})
    assert any("absence_check" in e for e in errors)


def test_absence_flags_duplicate_terms_across_traps():
    rows = [
        _row(id="q016", slice="trap", answerable=False, chunks=None, check_term="helm dep update"),
        _row(id="q017", slice="trap", answerable=False, chunks=None, check_term="helm dep update"),
    ]
    flags = absence_flags(rows, CHUNKS)
    assert len(flags) == 1 and "q016" in flags[0] and "q017" in flags[0]
