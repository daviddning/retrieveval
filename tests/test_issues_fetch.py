"""Parser tests for the k8s issues fetch: filters, normalization, digests."""

import hashlib
import json

from retrieveval.ingest.issues_fetch import issue_digest, parse_issue_node


def _node(
    number=101,
    title="Pod stuck in CrashLoopBackOff after node drain",
    body="Since upgrading to 1.31, pods on drained nodes enter CrashLoopBackOff "
    "instead of being rescheduled. The events show a back-off error repeated "
    "several times per minute, and the restart counter climbs until the pod "
    "is deleted manually. Restarting kubelet on the node does not help.",
    author="alice",
    closed_at="2026-01-02T00:00:00Z",
    comment_total=2,
    comment_nodes=None,
):
    comments = {
        "totalCount": comment_total,
        "nodes": comment_nodes
        or [{"author": {"login": "bob"}, "body": "The kubelet logs show the restart counts."}],
    }
    return {
        "number": number,
        "title": title,
        "body": body,
        "author": {"login": author},
        "closedAt": closed_at,
        "comments": comments,
    }


def test_accepts_human_thread():
    issue = parse_issue_node(_node())
    assert issue["number"] == 101
    assert issue["author"] == "alice"
    assert issue["comments"] == [
        {"author": "bob", "body": "The kubelet logs show the restart counts."}
    ]


def test_rejects_bot_author():
    assert parse_issue_node(_node(author="kubernetes-prow")) is None
    assert parse_issue_node(_node(author="k8s-ci-robot")) is None
    assert parse_issue_node(_node(author="some-app[bot]")) is None
    assert parse_issue_node(_node(author=None)) is None


def test_rejects_short_or_missing_body():
    assert parse_issue_node(_node(body="crash")) is None
    assert parse_issue_node(_node(body=None)) is None


def test_rejects_threads_without_comments():
    assert parse_issue_node(_node(comment_total=1)) is None


def test_drops_bot_and_empty_comments():
    comments = [
        {"author": {"login": "k8s-ci-robot"}, "body": "/close"},
        {"author": {"login": "carol"}, "body": "Resolved by reverting the feature gate."},
        {"author": {"login": "dan"}, "body": ""},
    ]
    issue = parse_issue_node(_node(comment_nodes=comments))
    assert issue["comments"] == [
        {"author": "carol", "body": "Resolved by reverting the feature gate."}
    ]


def test_drops_thread_when_all_comments_are_bot_noise():
    comments = [{"author": {"login": "kubernetes-prow"}, "body": "issue moved"}]
    assert parse_issue_node(_node(comment_nodes=comments)) is None


def test_digest_is_deterministic_and_content_sensitive():
    issue = parse_issue_node(_node())
    assert issue_digest(issue) == issue_digest(issue)
    changed = dict(issue, body=issue["body"] + " more")
    assert issue_digest(changed) != issue_digest(issue)
    # matches the documented recipe: sha256 over the canonical JSON of the pin fields
    payload = json.dumps(
        {k: issue[k] for k in ("number", "title", "body", "closed_at", "comments")},
        sort_keys=True,
        ensure_ascii=False,
    )
    assert issue_digest(issue) == hashlib.sha256(payload.encode("utf-8")).hexdigest()
