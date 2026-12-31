"""Fetch a pinned snapshot of kubernetes/kubernetes closed issues.

Walks closed issues most-recently-updated-first via the GraphQL API and keeps
human-written threads: body >= MIN_BODY_CHARS, >= MIN_COMMENTS comments, no
bot authors (comments by bots are dropped too). One JSON per thread lands in
data/raw/k8s-issues/, and the tracked manifest data/manifests/k8s-issues-v1.json
pins the snapshot (issue numbers + aggregate content sha). Resumable: the walk
checkpoint lives in data/raw/k8s-issues/_progress.json; a rerun continues it.

    GITHUB_TOKEN=$(gh auth token) uv run python -m retrieveval.ingest.issues_fetch
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from ..paths import MANIFEST_DIR, RAW_DIR

MIN_BODY_CHARS = 200
MIN_COMMENTS = 2
COMMENTS_PER_THREAD = 3
TARGET_THREADS = 11_000
MAX_PAGES = 400
PAGE_SLEEP = 0.4

BOT_AUTHORS = (
    "k8s-ci-robot",
    "kubernetes-prow",
    "k8s-triage-robot",
    "fejta-bot",
    "k8s-release-robot",
    "k8s-testing-robot",
    "k8s-ci-robot[bot]",
)

ISSUES_DIR = RAW_DIR / "k8s-issues"
PROGRESS_PATH = ISSUES_DIR / "_progress.json"
MANIFEST_PATH = MANIFEST_DIR / "k8s-issues-v1.json"

ISSUES_QUERY = """
query($cursor: String) {
  repository(owner: "kubernetes", name: "kubernetes") {
    issues(first: 100, after: $cursor, states: CLOSED,
            orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        closedAt
        author { login }
        comments(first: __COMMENTS__, orderBy: {field: UPDATED_AT, direction: DESC}) {
          totalCount
          nodes { author { login } body }
        }
      }
    }
  }
}
"""
# GraphQL has braces everywhere, so the count is substituted rather than formatted.
ISSUES_QUERY = ISSUES_QUERY.replace("__COMMENTS__", str(COMMENTS_PER_THREAD))


def _is_bot(login: str | None) -> bool:
    if not login:
        return True
    return login.endswith("[bot]") or login in BOT_AUTHORS


def parse_issue_node(node: dict) -> dict | None:
    """Normalize one GraphQL issue node, or None if a filter drops it."""
    body = (node.get("body") or "").strip()
    author = (node.get("author") or {}).get("login")
    comments = node.get("comments") or {}
    if _is_bot(author) or len(body) < MIN_BODY_CHARS:
        return None
    if int(comments.get("totalCount") or 0) < MIN_COMMENTS:
        return None
    kept = []
    for c in comments.get("nodes") or []:
        a = (c.get("author") or {}).get("login")
        text = (c.get("body") or "").strip()
        if text and not _is_bot(a):
            kept.append({"author": a, "body": text})
    if not kept:
        return None
    return {
        "number": int(node["number"]),
        "title": (node.get("title") or "").strip(),
        "body": body,
        "author": author,
        "closed_at": node.get("closedAt"),
        "comments": kept,
    }


def issue_digest(issue: dict) -> str:
    """Content hash over the pin fields (number, title, body, closed_at, comments)."""
    payload = json.dumps(
        {k: issue[k] for k in ("number", "title", "body", "closed_at", "comments")},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _graphql(token: str, cursor: str | None) -> dict:
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": ISSUES_QUERY, "variables": {"cursor": cursor}}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    last: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("errors"):
                raise RuntimeError(f"graphql errors: {str(data['errors'])[:200]}")
            return data["data"]
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"HTTP {exc.code}: bad token or rate limit; rerun later"
                ) from exc
            last = exc
        except (OSError, json.JSONDecodeError) as exc:
            last = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"graphql failed after retries: {last}")


def _load_progress() -> tuple[str | None, int, int]:
    if PROGRESS_PATH.exists():
        p = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        return p["cursor"], p["pages"], p["kept"]
    return None, 0, 0


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        print("GITHUB_TOKEN not set (e.g. GITHUB_TOKEN=$(gh auth token))")
        return 1

    if MANIFEST_PATH.exists():
        m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"pinned issues snapshot: {m['n_threads']} threads, retrieved {m['retrieved_at']}")
        print("delete data/manifests/k8s-issues-v1.json to re-fetch (re-pins the snapshot)")
        return 0

    ISSUES_DIR.mkdir(parents=True, exist_ok=True)
    cursor, pages, kept = _load_progress()
    seen = {int(p.stem) for p in ISSUES_DIR.glob("*.json") if p.stem.isdigit()}
    if pages:
        print(f"resuming walk: {pages} pages, {kept} threads kept")
    elif seen:
        kept = len(seen)  # fresh start over an existing partial fetch
        print(f"continuing collection: {kept} threads already on disk")

    while kept < TARGET_THREADS and pages < MAX_PAGES:
        data = _graphql(token, cursor)
        conn = data["repository"]["issues"]
        for node in conn["nodes"]:
            issue = parse_issue_node(node)
            if issue is None or issue["number"] in seen:
                continue
            seen.add(issue["number"])
            path = ISSUES_DIR / f"{issue['number']}.json"
            path.write_text(json.dumps(issue, ensure_ascii=False, indent=1), encoding="utf-8")
            kept += 1
        pages += 1
        if not conn["pageInfo"]["hasNextPage"]:
            break
        cursor = conn["pageInfo"]["endCursor"]
        PROGRESS_PATH.write_text(
            json.dumps({"cursor": cursor, "pages": pages, "kept": kept}),
            encoding="utf-8",
        )
        print(f"page {pages}: {kept} threads kept", flush=True)
        time.sleep(PAGE_SLEEP)

    if kept < TARGET_THREADS:
        print(f"stopped at {kept} threads (< {TARGET_THREADS}; no more pages or page cap)")
        return 1

    numbers = sorted(seen)
    digests = []
    for n in numbers:
        issue = json.loads((ISSUES_DIR / f"{n}.json").read_text(encoding="utf-8"))
        digests.append(issue_digest(issue))
    content_sha = hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()
    manifest = {
        "corpus": "k8s-issues",
        "source": "kubernetes/kubernetes",
        "walk": "closed issues, UPDATED_AT desc",
        "filters": {
            "min_body_chars": MIN_BODY_CHARS,
            "min_comments": MIN_COMMENTS,
            "comments_per_thread": COMMENTS_PER_THREAD,
            "bot_authors": BOT_AUTHORS,
        },
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pages_walked": pages,
        "n_threads": kept,
        "issue_numbers": numbers,
        "content_sha256": content_sha,
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    PROGRESS_PATH.unlink(missing_ok=True)
    print(f"wrote {MANIFEST_PATH}")
    print(f"{kept} threads, content sha256 {content_sha[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
