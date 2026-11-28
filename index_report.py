"""Write INDEX_REPORT.md: what is in the local index, and how the indexing runs went.

The index itself (chroma_db/, several GB) is not committed to the repository.
This report is the committed record of it. It reads the Chroma collection and
the ingest logs only: no network, no embedding calls, no cost.

    python index_report.py                       # writes INDEX_REPORT.md
    python index_report.py --log ingest-top-tasks.log --out INDEX_REPORT.md
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import settings
from ingest_sitemap import canonical_url, in_scope, load_scope

# Characters per Voyage token, measured on the first full run (about 850
# characters and 200 tokens per chunk).
CHARS_PER_TOKEN = 4.25
READ_PAGE = 5000

# Topics people ask about most (design.canada.ca/top-tasks-for-canada-ca.html),
# matching the groups in scope.toml. First match wins.
TOPICS = [
    ("Immigration, citizenship, passports", ["/en/immigration-refugees-citizenship/services/"]),
    ("Taxes and CRA account", ["/en/revenue-agency/", "/en/services/taxes/"]),
    ("EI", ["/en/services/benefits/ei", "/en/employment-social-development/programs/ei/"]),
    ("Pensions (CPP, OAS)", ["/en/services/benefits/publicpensions", "/en/employment-social-development/programs/pensions/"]),
    ("Dental care plan", ["/en/services/benefits/dental"]),
    ("Disability benefits", ["/en/services/benefits/disability", "/en/employment-social-development/programs/disability/"]),
    ("Other benefits, SIN, accounts, payments", ["/en/services/benefits/", "/en/employment-social-development/",
                                                 "/en/public-services-procurement/", "/en/government/"]),
]

LINE_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d) ")
WAIT = re.compile(r"waiting (\d+)s before retry")
FETCHED = re.compile(r"^\S+ \[\d+/\d+\] (\d+ chunks from|unchanged)")
# A gap longer than this between two log lines is a stopped run, not work.
MAX_GAP = 20 * 60


def topic_of(url: str) -> str:
    path = urlparse(url).path
    for label, prefixes in TOPICS:
        if any(path.startswith(p) for p in prefixes):
            return label
    return "Other"


def read_pages(collection) -> dict[str, dict]:
    """source URL -> {chunks, chars, title, author, status, lastmod}, read in pages small enough for SQLite."""
    pages: dict[str, dict] = defaultdict(lambda: {"chunks": 0, "chars": 0})
    offset = 0
    while True:
        batch = collection.get(include=["metadatas", "documents"], limit=READ_PAGE, offset=offset)
        if not batch["ids"]:
            break
        for meta, doc in zip(batch["metadatas"], batch["documents"]):
            meta = meta or {}
            page = pages[canonical_url(str(meta.get("source", "")))]
            page["chunks"] += 1
            page["chars"] += len(doc or "")
            for key in ("title", "author", "status", "lastmod"):
                if meta.get(key) and key not in page:
                    page[key] = meta[key]
        offset += len(batch["ids"])
        if len(batch["ids"]) < READ_PAGE:
            break
    return dict(pages)


def read_logs(paths) -> dict:
    stats = Counter()
    for path in paths:
        previous = None
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if FETCHED.match(line):
                stats["pages_logged"] += 1
            if "canada.ca: " in line and "waiting" in line:
                stats["retries"] += 1
                stats["retry_wait_s"] += int(WAIT.search(line).group(1)) if WAIT.search(line) else 0
            if "no answer from" in line:
                stats["set_aside"] += 1
            if re.search(r"\] (failed|skipped) ", line):
                stats["failed_or_skipped"] += 1
            match = LINE_TIME.match(line)
            if match:
                now = int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])
                if previous is not None:
                    gap = (now - previous) % 86400
                    if gap <= MAX_GAP:
                        stats["active_s"] += gap
                previous = now
        stats["logs"] += 1
    return stats


def table(rows, headers) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def n(value) -> str:
    return f"{value:,}"


def build_report(pages: dict[str, dict], logs: dict, scope: dict, collection_name: str,
                 disk_bytes: int | None = None, today: date | None = None) -> str:
    today = today or date.today()
    in_scope_pages = {u: p for u, p in pages.items()
                      if in_scope(u, scope["prefixes"], scope["languages"], scope["exclude"])}
    chunks = sum(p["chunks"] for p in pages.values())
    chars = sum(p["chars"] for p in pages.values())
    lines = [
        "# Index report",
        "",
        f"Generated {today.isoformat()} by `python index_report.py` from the local index "
        f"(collection `{collection_name}`, embeddings `{settings.EMBEDDING_MODEL}`). "
        "The index itself is not in the repository; this file records what it holds.",
        "",
        "## Totals",
        "",
        *table([
            ["Pages", n(len(pages))],
            ["Pages in the current scope (`scope.toml`)", n(len(in_scope_pages))],
            ["Chunks", n(chunks)],
            ["Embedded tokens (estimate)", n(round(chars / CHARS_PER_TOKEN))],
            *([["Size of `chroma_db/` on disk (all collections)", f"{disk_bytes / 1e9:.1f} GB"]] if disk_bytes else []),
        ], ["", "Count"]),
        "",
        "## By topic",
        "",
        "Topics follow canada.ca's list of most requested tasks.",
        "",
    ]
    by_topic: dict[str, list] = defaultdict(lambda: [0, 0])
    for url, page in pages.items():
        by_topic[topic_of(url)][0] += 1
        by_topic[topic_of(url)][1] += page["chunks"]
    order = [label for label, _ in TOPICS] + ["Other"]
    lines += table([[t, n(by_topic[t][0]), n(by_topic[t][1])] for t in order if t in by_topic],
                   ["Topic", "Pages", "Chunks"])

    lines += ["", "## By department", "", "From each page's `dcterms.creator`.", ""]
    by_author = Counter(p.get("author", "Not recorded yet") for p in pages.values())
    lines += table([[a, n(c)] for a, c in by_author.most_common(12)], ["Department", "Pages"])

    lines += ["", "## Freshness", ""]
    by_status = Counter(p.get("status", "untagged") for p in pages.values())
    labels = {"current": "Current", "previous_version": "Previous version (kept, ranked after current)",
              "archived": "Archived (kept, ranked after current)", "untagged": "Not tagged yet"}
    lines += table([[labels.get(s, s), n(c)] for s, c in by_status.most_common()], ["Status", "Pages"])
    lastmods = sorted(p["lastmod"] for p in pages.values() if p.get("lastmod"))
    if lastmods:
        lines += ["", f"Pages were last modified between {lastmods[0]} and {lastmods[-1]} (sitemap `lastmod`)."]

    if logs.get("logs"):
        lines += ["", "## Indexing runs", "", f"From {logs['logs']} log file(s).", ""]
        lines += table([
            ["Pages fetched or checked", n(logs["pages_logged"])],
            ["Time spent running", f"about {logs['active_s'] / 3600:.0f} h"],
            ["Retries after canada.ca stopped answering", n(logs["retries"])],
            ["Time spent waiting before retries", f"about {logs['retry_wait_s'] / 3600:.1f} h"],
            ["Pages set aside and retried at the end", n(logs["set_aside"])],
            ["Pages that failed or were skipped", n(logs["failed_or_skipped"])],
        ], ["", ""])
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", default=settings.COLLECTION)
    parser.add_argument("--persist-dir", default=settings.PERSIST_DIR)
    parser.add_argument("--log", action="append", help="Ingest log file; repeat for several. Default: ingest-*.log")
    parser.add_argument("--out", default="INDEX_REPORT.md")
    args = parser.parse_args(argv)

    import chromadb

    client = chromadb.PersistentClient(path=args.persist_dir)
    collection = client.get_collection(args.collection)
    settings.check_collection_model(collection)
    pages = read_pages(collection)
    logs = read_logs(args.log or sorted(str(p) for p in Path(".").glob("ingest-*.log")))
    disk = sum(f.stat().st_size for f in Path(args.persist_dir).rglob("*") if f.is_file())
    report = build_report(pages, logs, load_scope(), args.collection, disk)
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
