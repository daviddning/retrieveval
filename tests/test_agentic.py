"""chat_turn contract + the agentic loop/decompose/verify/metrics on fakes (no API)."""

import io
import json

from retrieveval import llm
from retrieveval.agentic import metrics
from retrieveval.agentic.decompose import plan_subqueries, run_decompose
from retrieveval.agentic.loop import hallucinated_citations, run_episode
from retrieveval.agentic.verify import subclaim_coverage, verify_subclaim

# --- chat_turn ---------------------------------------------------------------


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_chat_turn_returns_content_and_tool_calls(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        body = {
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "retrieve", "arguments": '{"query": "x"}'},
                            }
                        ],
                    }
                }
            ],
        }
        return _FakeResp(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    usage = {}
    turn = llm.chat_turn(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "retrieve"}}],
        usage_out=usage,
    )
    assert turn["tool_calls"][0]["function"]["name"] == "retrieve"
    assert turn["content"] == ""
    assert captured["payload"]["tools"][0]["function"]["name"] == "retrieve"
    assert usage["usage"]["prompt_tokens"] == 5


def test_chat_returns_content_only(monkeypatch):
    body = {"choices": [{"message": {"content": "hello", "tool_calls": None}}]}

    def fake_urlopen(req, timeout=None):
        return _FakeResp(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    assert llm.chat([{"role": "user", "content": "hi"}]) == "hello"


# --- loop ---------------------------------------------------------------------

CHUNKS = {
    "a#0": {"id": "a#0", "text": "The default grace period is 30 seconds."},
    "b#1": {"id": "b#1", "text": "The field is terminationGracePeriodSeconds."},
}


class _Hit:
    def __init__(self, chunk_id):
        self.chunk_id = chunk_id


class _Retriever:
    def __init__(self, ids=("a#0", "b#1")):
        self.ids = list(ids)
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return [_Hit(c) for c in self.ids[:k]]


def _tool_call(call_id="c1", query="grace period default", k=2):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "retrieve", "arguments": json.dumps({"query": query, "k": k})},
    }


def _chat_seq(turns):
    state = {"n": 0, "tools_flags": []}

    def fn(messages, *, tools=None, usage_out=None, **kw):
        state["tools_flags"].append(tools is not None)
        turn = turns[state["n"]]
        state["n"] += 1
        if usage_out is not None:
            usage_out.update(
                {
                    "usage": turn.get("usage", {"prompt_tokens": 100, "completion_tokens": 10}),
                    "served_model": "deepseek-flash",
                    "provider": "deepseek",
                }
            )
        return turn["message"]

    return fn, state


def test_episode_searches_once_then_answers():
    turns = [
        {"message": {"content": "", "tool_calls": [_tool_call()]}},
        {"message": {"content": "The default is 30 seconds [a#0].", "tool_calls": None}},
    ]
    fn, state = _chat_seq(turns)
    retriever = _Retriever()
    row = run_episode("What is the default grace period?", retriever, CHUNKS, chat_fn=fn)
    assert row["tool_calls"] == 1
    assert row["queries"] == ["grace period default"]
    assert row["retrieved_ids"] == ["a#0", "b#1"]
    assert row["cited_ids"] == ["a#0"]
    assert row["hallucinated_citations"] == []
    assert row["refused"] is False
    assert row["prompt_tokens"] == 200
    assert state["tools_flags"] == [True, True]


def test_episode_flags_hallucinated_citation():
    turns = [
        {"message": {"content": "It is 30 seconds [ghost/doc#9].", "tool_calls": None}},
    ]
    fn, _ = _chat_seq(turns)
    row = run_episode("q", _Retriever(), CHUNKS, chat_fn=fn)
    assert row["hallucinated_citations"] == ["ghost/doc#9"]
    assert row["cited_ids"] == []


def test_episode_respects_tool_call_cap():
    turns = [
        {"message": {"content": "", "tool_calls": [_tool_call("c1")]}},
        {"message": {"content": "", "tool_calls": [_tool_call("c2")]}},
        {"message": {"content": "Final answer [a#0].", "tool_calls": None}},
    ]
    fn, state = _chat_seq(turns)
    row = run_episode("q", _Retriever(), CHUNKS, chat_fn=fn, max_tool_calls=2)
    assert row["tool_calls"] == 2
    assert state["tools_flags"] == [True, True, False]
    assert row["answer"] == "Final answer [a#0]."


def test_episode_respects_prompt_token_cap():
    turns = [
        {
            "message": {"content": "", "tool_calls": [_tool_call()]},
            "usage": {"prompt_tokens": 30_000, "completion_tokens": 5},
        },
        {"message": {"content": "Answer [a#0].", "tool_calls": None}},
    ]
    fn, state = _chat_seq(turns)
    row = run_episode("q", _Retriever(), CHUNKS, chat_fn=fn, max_prompt_tokens=25_000)
    assert state["tools_flags"] == [True, False]
    assert row["answer"] == "Answer [a#0]."


def test_episode_refusal_and_hallucination_helper():
    fn, _ = _chat_seq([{"message": {"content": "NOT_IN_CORPUS", "tool_calls": None}}])
    row = run_episode("q", _Retriever(), CHUNKS, chat_fn=fn)
    assert row["refused"] is True
    assert hallucinated_citations("see [x/y#3] and [30s]", {"x/y#3"}) == []
    assert hallucinated_citations("see [x/y#4]", {"x/y#3"}) == ["x/y#4"]


# --- decompose ----------------------------------------------------------------


def test_plan_subqueries_parses_and_falls_back():
    def fake(messages, **kw):
        return '{"subqueries": ["q one", "q two"]}'

    subs, _ = plan_subqueries("question?", chat_fn=fake)
    assert subs == ["q one", "q two"]

    def bad(messages, **kw):
        return "no json here"

    subs2, _ = plan_subqueries("question?", chat_fn=bad)
    assert subs2 == ["question?"]


def test_run_decompose_dedupes_and_answers():
    calls = {"n": 0}

    def fake(messages, **kw):
        calls["n"] += 1
        if kw.get("json_mode"):
            return '{"subqueries": ["term one", "term two"]}'
        return "The default is 30 seconds [a#0]."

    retriever = _Retriever()
    row = run_decompose("What is the default?", retriever, CHUNKS, chat_fn=fake)
    assert row["queries"] == ["term one", "term two"]
    assert row["retrieved_ids"] == ["a#0", "b#1"]  # deduped across the two searches
    assert row["cited_ids"] == ["a#0"]
    assert row["tool_calls"] == 2


# --- verify + metrics ---------------------------------------------------------


def test_verify_subclaim_and_coverage():
    def fake(messages, **kw):
        return '{"supported": true, "evidence_ids": ["a#0"]}'

    v = verify_subclaim("The default is 30s.", [CHUNKS["a#0"]], chat_fn=fake)
    assert v["supported"] is True and v["evidence_ids"] == ["a#0"]

    q = {
        "subclaims": [
            {"text": "s1", "gold_chunk_ids": ["a#0"]},
            {"text": "s2", "gold_chunk_ids": ["b#1"]},
        ]
    }
    cov = subclaim_coverage(q, [CHUNKS["a#0"]], chat_fn=fake)
    assert cov["n"] == 2 and cov["supported"] == 2 and cov["rate"] == 1.0


def test_metrics_summarize_arm_and_refinements():
    assert metrics.refined_queries(["a", "a", "b", "c", "b"]) == 2
    rows = [
        {
            "slice": "multi_hop",
            "refused": False,
            "verdict": {"correct": True, "refused": False},
            "usage": {"usage": {"prompt_tokens": 1000, "completion_tokens": 20}},
            "tool_calls": 2,
            "queries": ["a", "b"],
            "hallucinated_citations": [],
        },
        {
            "slice": "multi_hop",
            "refused": True,
            "verdict": {"correct": False, "refused": True},
            "usage": {"usage": {"prompt_tokens": 500, "completion_tokens": 10}},
            "tool_calls": 1,
            "queries": ["a"],
            "hallucinated_citations": [],
        },
        {
            "slice": "trap",
            "refused": False,
            "verdict": {"refused": False},
            "usage": {"usage": {"prompt_tokens": 100, "completion_tokens": 5}},
            "tool_calls": 1,
            "queries": ["x"],
            "hallucinated_citations": [],
        },
    ]
    s = metrics.summarize_arm(rows)
    assert s["n"] == 2 and s["correct"] == 1 and s["correct_rate"] == 0.5
    assert s["refused_rate"] == 0.5
    assert s["tokens_per_correct"] == (1000 + 20 + 500 + 10 + 100 + 5) / 1
    assert s["tool_calls_mean"] == 1.5
    assert s["refined_queries"] == 1
    assert s["hallucinated_citations"] == 0
    assert s["false_confidence_rate"] == 1.0
