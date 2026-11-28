"""Index canada.ca benefits pages from the official sitemaps, in English and French.

Replaces the link-walking crawl in rag_data.py with the site's own page list:

1. Read the per-section sitemaps listed in scope.toml (the full list is in
   the sitemap index at https://www.canada.ca/sitemap.xml).
2. Keep only pages in the languages and sections listed in scope.toml
   (English, 24 whole canada.ca sections), minus any `exclude` patterns.
3. Skip every page robots.txt disallows, including its wildcard rules.
4. Fetch pages politely: one at a time, with a delay between requests.
5. Store chunks under stable IDs, so running the script again updates pages
   in place instead of adding copies. Unchanged pages are skipped, and a chunk
   whose text is already stored for another page is not stored twice.
6. Tag every chunk as current, a previous version or archived, with its
   effective and modified dates (see freshness.py). Older pages are kept;
   query_rag.py ranks current ones first.

Usage:
    python ingest_sitemap.py --inventory pages.csv   # every English page, no page fetches
    python ingest_sitemap.py --dry-run          # list the pages it would index, with a cost estimate
    python ingest_sitemap.py --max-pages 100    # index the first 100 pages
    python ingest_sitemap.py --rebuild          # drop the old index first
    python ingest_sitemap.py --retag            # add freshness tags to stored chunks, offline
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import bs4
import requests
from dotenv import load_dotenv

import freshness
import settings

SITE = "https://www.canada.ca"
SITEMAP_INDEX = f"{SITE}/sitemap.xml"
ROBOTS_URL = f"{SITE}/robots.txt"
SCOPE_FILE = Path(__file__).with_name("scope.toml")
# Used only when scope.toml is missing.
DEFAULT_SCOPE = {
    "languages": ["en"],
    "sitemaps": [f"{SITE}/en/services.sitemap.xml"],
    "prefixes": ["/en/services/benefits/"],
    "exclude": [],
}
# For estimates, measured on the first 5,700 pages of the full run
# (2026-11-27): about 31 chunks of about 200 tokens per page (reports pages
# are long), and about 2 seconds per page including the 1 second delay.
CHUNKS_PER_PAGE = 31
TOKENS_PER_CHUNK = 200
SECONDS_PER_PAGE_OVERHEAD = 1.0
COLLECTION = settings.COLLECTION
PERSIST_DIR = settings.PERSIST_DIR
USER_AGENT = "service-canada-assistent-example/1.0"
SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


# ---------------------------------------------------------------- URLs


def canonical_url(url: str) -> str:
    """Drop the query string and fragment (utm_ tags and the like) so one page has one URL."""
    parsed = urlparse(url.strip())
    return urlunparse((parsed.scheme, parsed.netloc.lower(), parsed.path, "", "", ""))


def language_of(url: str) -> str:
    path = urlparse(url).path
    if path.startswith("/fr/"):
        return "fr"
    if path.startswith("/en/"):
        return "en"
    return "unknown"


# ---------------------------------------------------------------- robots.txt


@dataclass
class RobotsRules:
    """robots.txt rules for one user agent, with * and $ wildcards.

    Before Python 3.13, urllib.robotparser matches rules as plain prefixes, so a
    rule such as `Disallow: /en/*/search.html` (which canada.ca uses) never
    matches on Python 3.12, the version this project uses. This follows the
    wildcard rules from RFC 9309 on every version.
    """

    allow: list[str] = field(default_factory=list)
    disallow: list[str] = field(default_factory=list)
    crawl_delay: float | None = None

    @classmethod
    def parse(cls, text: str, user_agent: str = USER_AGENT) -> "RobotsRules":
        groups: list[tuple[list[str], RobotsRules]] = []
        agents: list[str] = []
        current: RobotsRules | None = None
        last_was_agent = False
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if not last_was_agent:
                    agents = []
                    current = cls()
                    groups.append((agents, current))
                agents.append(value.lower())
                last_was_agent = True
                continue
            last_was_agent = False
            if current is None:
                continue
            if key == "disallow" and value:
                current.disallow.append(value)
            elif key == "allow" and value:
                current.allow.append(value)
            elif key == "crawl-delay":
                try:
                    current.crawl_delay = float(value)
                except ValueError:
                    pass

        name = user_agent.split("/", 1)[0].lower()
        for group_agents, rules in groups:
            if any(agent != "*" and agent in name for agent in group_agents):
                return rules
        for group_agents, rules in groups:
            if "*" in group_agents:
                return rules
        return cls()

    @staticmethod
    def _pattern(rule: str) -> re.Pattern:
        anchored = rule.endswith("$")
        body = re.escape(rule.rstrip("$")).replace(r"\*", ".*")
        return re.compile("^" + body + ("$" if anchored else ""))

    def allowed(self, url: str) -> bool:
        """Longest matching rule wins; Allow wins a tie."""
        parsed = urlparse(url)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        best_len, verdict = -1, True
        for rule in self.disallow:
            if self._pattern(rule).match(path) and len(rule) > best_len:
                best_len, verdict = len(rule), False
        for rule in self.allow:
            if self._pattern(rule).match(path) and len(rule) >= best_len:
                best_len, verdict = len(rule), True
        return verdict


# ---------------------------------------------------------------- sitemaps


def load_scope(path: Path = SCOPE_FILE) -> dict:
    """Languages, sitemaps and prefixes to index, from scope.toml.

    `sections` (whole canada.ca sections such as "employment-social-development")
    expand to that section's sitemap and its pages; `sitemaps` and `prefixes`
    add finer-grained entries on top.
    """
    if not path.exists():
        return dict(DEFAULT_SCOPE)
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    languages = raw.get("languages", DEFAULT_SCOPE["languages"])
    sections = raw.get("sections", [])
    sitemaps = [f"{SITE}/{lang}/{section}.sitemap.xml" for section in sections for lang in languages]
    prefixes = []
    for section in sections:
        for lang in languages:
            prefixes += [f"/{lang}/{section}/", f"/{lang}/{section}.html"]
    sitemaps += [s for s in raw.get("sitemaps", []) if s not in sitemaps]
    prefixes += [p for p in raw.get("prefixes", []) if p not in prefixes]
    if not sitemaps and not prefixes:
        return dict(DEFAULT_SCOPE)
    return {
        "languages": languages,
        "sitemaps": sitemaps,
        "prefixes": prefixes,
        "exclude": raw.get("exclude", []),
    }


def parse_sitemap_entries(xml_text: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (child sitemap URLs, [(page URL, lastmod)]) from a sitemap or sitemap index."""
    root = ET.fromstring(xml_text.strip().encode())
    children = [
        loc.text.strip()
        for sm in root.iter(f"{SITEMAP_NS}sitemap")
        for loc in sm.iter(f"{SITEMAP_NS}loc")
        if loc.text
    ]
    entries = []
    for url in root.iter(f"{SITEMAP_NS}url"):
        loc = url.find(f"{SITEMAP_NS}loc")
        if loc is None or not loc.text:
            continue
        lastmod = url.find(f"{SITEMAP_NS}lastmod")
        entries.append((loc.text.strip(), (lastmod.text or "").strip()[:10] if lastmod is not None else ""))
    return children, entries


def parse_sitemap(xml_text: str) -> tuple[list[str], list[str]]:
    """Return (child sitemap URLs, page URLs) from a sitemap or sitemap index."""
    root = ET.fromstring(xml_text.strip().encode())
    children = [el.text.strip() for el in root.iter(f"{SITEMAP_NS}sitemap/{SITEMAP_NS}loc") if el.text]
    if not children:
        children = [
            loc.text.strip()
            for sm in root.iter(f"{SITEMAP_NS}sitemap")
            for loc in sm.iter(f"{SITEMAP_NS}loc")
            if loc.text
        ]
    pages = [
        loc.text.strip()
        for url in root.iter(f"{SITEMAP_NS}url")
        for loc in url.iter(f"{SITEMAP_NS}loc")
        if loc.text
    ]
    return children, pages


def in_scope(url: str, prefixes, languages=None, exclude=()) -> bool:
    path = urlparse(url).path
    if languages and language_of(url) not in languages:
        return False
    if any(pattern in path for pattern in exclude):
        return False
    return any(path.startswith(prefix) for prefix in prefixes)


def select_pages(urls, prefixes, robots: RobotsRules, max_pages: int | None = None, languages=None, exclude=()):
    """Canonicalize, filter by language, prefix and robots.txt, and drop duplicate URLs."""
    kept, skipped_robots, seen = [], [], set()
    for url in urls:
        url = canonical_url(url)
        parsed = urlparse(url)
        if parsed.netloc != "www.canada.ca" or not parsed.path.endswith(".html"):
            continue
        if languages and language_of(url) not in languages:
            continue
        if any(pattern in parsed.path for pattern in exclude):
            continue
        if not any(parsed.path.startswith(prefix) for prefix in prefixes):
            continue
        if url in seen:
            continue
        seen.add(url)
        if not robots.allowed(url):
            skipped_robots.append(url)
            continue
        kept.append(url)
    # Current pages first, so text shared with an older version is stored under the current page.
    kept.sort(key=lambda u: (freshness.classify(u)["status"] != freshness.CURRENT, u))
    if max_pages:
        kept = kept[:max_pages]
    return kept, skipped_robots


# ---------------------------------------------------------------- pages and chunks


def normalize(text: str) -> str:
    return " ".join(text.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main_text(html: str) -> str:
    """Text of the page's <main> element, which leaves out the menus and footer."""
    soup = bs4.BeautifulSoup(html, "html.parser", parse_only=bs4.SoupStrainer("main"))
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def modified_date(html: str) -> str | None:
    """The page's dcterms.modified date (YYYY-MM-DD), which canada.ca sets on every page."""
    soup = bs4.BeautifulSoup(html, "html.parser", parse_only=bs4.SoupStrainer("meta"))
    tag = soup.find("meta", attrs={"name": "dcterms.modified"})
    return tag["content"][:10] if tag and tag.get("content") else None


def page_details(html: str) -> dict:
    """The page's title and the department that published it, for attribution.

    canada.ca's terms allow non-commercial reproduction if the copy names the
    page's complete title and its author, and says where the original is.
    """
    soup = bs4.BeautifulSoup(html, "html.parser", parse_only=bs4.SoupStrainer(["meta", "title"]))
    details = {}
    title = soup.find("meta", attrs={"name": "dcterms.title"})
    if title and title.get("content", "").strip():
        details["title"] = title["content"].strip()
    elif soup.title and soup.title.get_text(strip=True):
        details["title"] = re.sub(r"\s+-\s+Canada\.ca$", "", soup.title.get_text(strip=True))
    author = soup.find("meta", attrs={"name": "dcterms.creator"})
    if author and author.get("content", "").strip():
        details["author"] = author["content"].strip()
    return details


# Bumped when chunks start carrying new page-level metadata. A page stored with
# an older version is fetched again once (not re-embedded) to fill it in.
META_VERSION = 2


def chunk_page(url: str, text: str, splitter, extra: dict | None = None):
    """Split a page into chunks with IDs that stay the same across runs."""
    page_hash = sha(normalize(text))
    url_key = sha(url)[:16]
    chunks = []
    for index, piece in enumerate(splitter.split_text(text)):
        chunks.append(
            {
                "id": f"{url_key}-{index:04d}",
                "text": piece,
                "metadata": {
                    "source": url,
                    "language": language_of(url),
                    "chunk_index": index,
                    "page_hash": page_hash,
                    "chunk_hash": sha(normalize(piece)),
                    **(extra or {}),
                },
            }
        )
    return page_hash, chunks


# canada.ca sometimes stops answering for a while (the first full run saw
# blocks of about 200 timeouts in a row). Waiting 30 seconds on each page of
# such a block cost about 12 hours. Instead: short timeouts, then back off and
# retry the same page, so the run pauses once and loses no pages.
TIMEOUT = (10, 20)  # seconds to connect, seconds to read
BACKOFF = (30, 60, 120, 300, 600, 900)  # seconds to wait before each retry
RETRY_STATUS = {429, 500, 502, 503, 504}

# A page that does not answer is put aside and retried after all the others,
# so one slow page does not hold up the run. After this many pages in a row
# get no answer, canada.ca is likely throttling the whole run: the next page
# goes back to waiting with BACKOFF, so the run does not hammer the site.
SKIP_IN_A_ROW = 5


class PoliteSession:
    """requests.Session that waits between requests and backs off when the site struggles."""

    def __init__(self, delay: float, session: requests.Session | None = None, backoff=BACKOFF, log=print):
        self.delay = delay
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = os.environ.get("USER_AGENT", USER_AGENT)
        self.backoff = tuple(backoff)
        self.log = log
        self.waited = 0.0
        self._last = 0.0

    def _get_once(self, url: str) -> requests.Response:
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            return self.session.get(url, timeout=TIMEOUT)
        finally:
            self._last = time.monotonic()

    def try_once(self, url: str) -> requests.Response | None:
        """One GET with no retries. None if canada.ca did not answer (timeout, 429, 5xx)."""
        try:
            response = self._get_once(url)
        except (requests.Timeout, requests.ConnectionError):
            return None
        return None if response.status_code in RETRY_STATUS else response

    def get(self, url: str) -> requests.Response:
        """GET with retries; raises the last error, or returns the last response, once retries run out."""
        for attempt in range(len(self.backoff) + 1):
            try:
                response = self._get_once(url)
                if response.status_code not in RETRY_STATUS:
                    return response
                problem = f"HTTP {response.status_code}"
                retry_after = response.headers.get("Retry-After", "") if hasattr(response, "headers") else ""
            except (requests.Timeout, requests.ConnectionError) as exc:
                response, problem, retry_after = None, type(exc).__name__, ""
                last_error = exc
            if attempt == len(self.backoff):
                break
            pause = self.backoff[attempt]
            if retry_after.isdigit():
                pause = max(pause, int(retry_after))
            self.log(f"canada.ca: {problem} on {url}; waiting {pause}s before retry {attempt + 1} of {len(self.backoff)}")
            self.waited += pause
            time.sleep(pause)
        if response is not None:
            return response
        raise last_error


# ---------------------------------------------------------------- index


# SQLite refuses a query with more than 32766 variables. Chroma's get() with no
# limit binds one variable per stored chunk, so it dies once a collection passes
# about 32,000 chunks ("too many SQL variables").
GET_PAGE = 5000


class Index:
    """The parts of Chroma this script needs: look up, replace and delete by page."""

    def __init__(self, store, page_size: int = GET_PAGE):
        self.store = store
        self.collection = store._collection
        self.page_size = page_size

    def _get(self, include: list[str]) -> dict:
        """Every record, read in pages small enough for SQLite."""
        ids: list = []
        metadatas: list = []
        documents: list = []
        offset = 0
        want_documents = "documents" in include
        while True:
            batch = self.collection.get(include=include, limit=self.page_size, offset=offset)
            got = len(batch["ids"])
            if not got:
                break
            ids.extend(batch["ids"])
            metadatas.extend(batch["metadatas"] or [])
            if want_documents:
                documents.extend(batch["documents"] or [])
            if got < self.page_size:
                break
            offset += got
        result = {"ids": ids, "metadatas": metadatas}
        if want_documents:
            result["documents"] = documents
        return result

    def stored_pages(self) -> dict[str, str | None]:
        """source URL -> page_hash (None for chunks from the old crawler)."""
        data = self._get(["metadatas"])
        pages: dict[str, str | None] = {}
        for meta in data["metadatas"]:
            meta = meta or {}
            source = canonical_url(str(meta.get("source", "")))
            pages.setdefault(source, meta.get("page_hash"))
        return pages

    def stored_lastmods(self) -> dict[str, str]:
        """source URL -> sitemap lastmod recorded when the page was indexed.

        Pages stored before META_VERSION are left out, so they are fetched once
        more to pick up their title and author.
        """
        data = self._get(["metadatas"])
        found: dict[str, str] = {}
        for meta in data["metadatas"]:
            meta = meta or {}
            if meta.get("lastmod") and int(meta.get("meta_version", 1)) >= META_VERSION:
                found.setdefault(canonical_url(str(meta.get("source", ""))), meta["lastmod"])
        return found

    def chunk_hashes(self, exclude_source: str | None = None) -> set[str]:
        data = self._get(["metadatas", "documents"])
        hashes = set()
        for meta, doc in zip(data["metadatas"], data["documents"]):
            meta = meta or {}
            if exclude_source and canonical_url(str(meta.get("source", ""))) == exclude_source:
                continue
            hashes.add(meta.get("chunk_hash") or sha(normalize(doc or "")))
        return hashes

    def delete_page(self, url: str) -> int:
        """Delete every chunk of a page, including utm_ variants of its URL."""
        data = self._get(["metadatas"])
        ids = [
            chunk_id
            for chunk_id, meta in zip(data["ids"], data["metadatas"])
            if canonical_url(str((meta or {}).get("source", ""))) == url
        ]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def page_chunks(self) -> dict[str, list[tuple[str, dict, str]]]:
        """source URL -> [(chunk id, metadata, text)], in page order."""
        data = self._get(["metadatas", "documents"])
        pages: dict[str, list] = {}
        for chunk_id, meta, doc in zip(data["ids"], data["metadatas"], data["documents"]):
            meta = meta or {}
            pages.setdefault(canonical_url(str(meta.get("source", ""))), []).append((chunk_id, meta, doc or ""))
        for chunks in pages.values():
            chunks.sort(key=lambda c: (c[1].get("chunk_index", 0), c[0]))
        return pages

    def is_tagged(self, url: str) -> bool:
        data = self.collection.get(where={"source": url}, limit=1, include=["metadatas"])
        return bool(data["metadatas"]) and "status" in (data["metadatas"][0] or {})

    def needs_metadata(self, url: str, fields: dict) -> bool:
        """True if the stored page is missing any of these fields or has other values."""
        data = self.collection.get(where={"source": url}, limit=1, include=["metadatas"])
        if not data["metadatas"]:
            return False
        meta = data["metadatas"][0] or {}
        return any(meta.get(key) != value for key, value in fields.items())

    def set_page_metadata(self, url: str, fields: dict) -> int:
        """Merge fields into every chunk of a page. Updates metadata only; nothing is re-embedded."""
        data = self.collection.get(where={"source": url}, include=["metadatas"])
        if not data["ids"]:
            return 0
        self.collection.update(
            ids=data["ids"],
            metadatas=[{**(m or {}), **fields} for m in data["metadatas"]],
        )
        return len(data["ids"])

    def add(self, chunks, pause: float = 21.0, log=print) -> None:
        """Embed and store chunks. Voyage's free tier allows 3 requests a minute, and its client does not wait that out."""
        for attempt in range(6):
            try:
                self.store.add_texts(
                    texts=[c["text"] for c in chunks],
                    metadatas=[c["metadata"] for c in chunks],
                    ids=[c["id"] for c in chunks],
                )
                return
            except Exception as exc:
                if attempt == 5 or not _is_rate_limit(exc):
                    raise
                wait = max(pause, 21.0)  # Voyage limits are per minute; wait out a good part of it
                log(f"Voyage rate limit reached; waiting {wait:.0f}s before retry {attempt + 1}")
                time.sleep(wait)


def _is_rate_limit(exc: BaseException) -> bool:
    return type(exc).__name__ == "RateLimitError" or getattr(exc, "http_status", None) == 429


def ingest(
    urls,
    index: Index,
    fetcher: PoliteSession,
    splitter,
    embed_batch: int = settings.EMBED_BATCH,
    embed_pause: float = settings.EMBED_PAUSE,
    log=print,
    lastmods: dict[str, str] | None = None,
):
    """Index pages; returns counts. Safe to run again: unchanged pages are skipped.

    With `lastmods` (page URL -> sitemap lastmod), a page whose stored lastmod
    matches the sitemap is skipped without being fetched, so an interrupted
    run resumes quickly.
    """
    stats = {"added_pages": 0, "updated_pages": 0, "unchanged_pages": 0, "skipped_by_lastmod": 0,
             "retagged_pages": 0, "failed_pages": 0, "deferred_pages": 0,
             "chunks_added": 0, "duplicate_chunks_skipped": 0, "chunks_deleted": 0}
    lastmods = lastmods or {}
    stored = index.stored_pages()
    stored_lastmod = index.stored_lastmods() if lastmods else {}
    known_chunks = index.chunk_hashes()
    pending: list[dict] = []

    def flush():
        while pending:
            batch, pending[:] = pending[:embed_batch], pending[embed_batch:]
            index.add(batch, pause=embed_pause, log=log)
            stats["chunks_added"] += len(batch)
            if pending and embed_pause:
                time.sleep(embed_pause)

    def handle(number: int, url: str, response, lastmod: str):
        nonlocal known_chunks
        final = canonical_url(response.url or url)
        if response.status_code != 200 or "/errors/" in final:
            log(f"[{number}/{len(urls)}] skipped {url}: HTTP {response.status_code}")
            stats["failed_pages"] += 1
            return
        text = main_text(response.text)
        if not text:
            log(f"[{number}/{len(urls)}] skipped {url}: no <main> text")
            stats["failed_pages"] += 1
            return

        fresh = freshness.classify(url, text, modified_date(response.text))
        fresh.update(page_details(response.text))
        fresh["meta_version"] = META_VERSION
        if lastmod:
            fresh["lastmod"] = lastmod
        page_hash, chunks = chunk_page(url, text, splitter, fresh)
        if stored.get(url) == page_hash:
            stats["unchanged_pages"] += 1
            if index.needs_metadata(url, fresh):
                index.set_page_metadata(url, fresh)
                stats["retagged_pages"] += 1
                log(f"[{number}/{len(urls)}] unchanged, tagged {fresh['status']} {url}")
            else:
                log(f"[{number}/{len(urls)}] unchanged {url}")
            return

        if url in stored:
            flush()
            stats["chunks_deleted"] += index.delete_page(url)
            known_chunks = index.chunk_hashes()
            stats["updated_pages"] += 1
        else:
            stats["added_pages"] += 1

        new = []
        for chunk in chunks:
            h = chunk["metadata"]["chunk_hash"]
            if h in known_chunks:
                stats["duplicate_chunks_skipped"] += 1
                continue
            known_chunks.add(h)
            new.append(chunk)
        stored[url] = page_hash
        pending.extend(new)
        tag = "" if fresh["status"] == freshness.CURRENT else f" ({fresh['status']})"
        log(f"[{number}/{len(urls)}] {len(new)} chunks from {url}{tag}")
        if len(pending) >= embed_batch:
            flush()

    def fetch_with_backoff(number: int, url: str):
        try:
            return fetcher.get(url)
        except requests.RequestException as exc:
            log(f"[{number}/{len(urls)}] failed {url}: {exc} (retried; a later run tries it again)")
            stats["failed_pages"] += 1
            return None

    try_once = getattr(fetcher, "try_once", None)
    deferred: list[tuple[int, str, str]] = []
    no_answer_in_a_row = 0
    started = time.monotonic()
    fetched = logged = 0
    for number, url in enumerate(urls, 1):
        if fetched and fetched % 100 == 0 and fetched != logged:
            logged = fetched
            rate = (time.monotonic() - started) / fetched
            left = (len(urls) - number) * rate
            log(f"progress: {number - 1:,}/{len(urls):,} pages, {rate:.1f}s per page, about {left / 3600:.1f} h left; "
                + " ".join(f"{k}={v}" for k, v in stats.items() if v))
        lastmod = lastmods.get(url, "")
        if lastmod and stored_lastmod.get(url) == lastmod:
            stats["unchanged_pages"] += 1
            stats["skipped_by_lastmod"] += 1
            continue
        fetched += 1
        if try_once and no_answer_in_a_row < SKIP_IN_A_ROW:
            response = try_once(url)
            if response is None:
                no_answer_in_a_row += 1
                deferred.append((number, url, lastmod))
                stats["deferred_pages"] += 1
                log(f"[{number}/{len(urls)}] no answer from {url}; moving on, will retry it at the end")
                continue
        else:
            response = fetch_with_backoff(number, url)
            if response is None:
                continue
        no_answer_in_a_row = 0
        handle(number, url, response, lastmod)

    if deferred:
        flush()
        log(f"retrying {len(deferred)} pages that did not answer the first time")
    for number, url, lastmod in deferred:
        response = fetch_with_backoff(number, url)
        if response is not None:
            handle(number, url, response, lastmod)
    flush()
    return stats


def retag(index: Index, log=print) -> dict:
    """Add freshness tags to chunks already stored, from their URL and text.

    Offline: no page fetches and no embedding calls, so it is free and fast.
    Uses "Page details YYYY-MM-DD" from the stored text as the modified date.
    """
    counts = {freshness.CURRENT: 0, freshness.PREVIOUS: 0, freshness.ARCHIVED: 0}
    for url, chunks in index.page_chunks().items():
        text = "\n".join(c[2] for c in chunks)
        fields = freshness.classify(url, text)
        index.collection.update(
            ids=[c[0] for c in chunks],
            metadatas=[{**c[1], **fields} for c in chunks],
        )
        counts[fields["status"]] += 1
        if fields["status"] != freshness.CURRENT:
            log(f"{fields['status']}: {url}")
    return counts


# ---------------------------------------------------------------- command line


def collect_entries(fetcher: PoliteSession, sitemaps: list[str], log=print) -> dict[str, str]:
    """Page URL -> sitemap lastmod, from the sitemaps (and any child sitemaps they list)."""
    entries: dict[str, str] = {}
    queue = list(sitemaps)
    seen: set[str] = set()
    while queue:
        sitemap = queue.pop(0)
        if sitemap in seen:
            continue
        seen.add(sitemap)
        try:
            response = fetcher.get(sitemap)
            response.raise_for_status()
        except requests.RequestException as exc:
            log(f"skipped sitemap {sitemap}: {exc}")
            continue
        children, pages = parse_sitemap_entries(response.text)
        queue.extend(children)
        for url, lastmod in pages:
            entries.setdefault(canonical_url(url), lastmod)
    return entries


def collect_urls(fetcher: PoliteSession, sitemaps: list[str]) -> list[str]:
    urls: list[str] = []
    queue = list(sitemaps)
    seen: set[str] = set()
    while queue:
        sitemap = queue.pop(0)
        if sitemap in seen:
            continue
        seen.add(sitemap)
        response = fetcher.get(sitemap)
        response.raise_for_status()
        children, pages = parse_sitemap(response.text)
        queue.extend(children)
        urls.extend(pages)
    return urls


def estimate(pages: int, delay: float = 1.0) -> str:
    """Rough crawl time and Voyage cost for a number of pages."""
    chunks = pages * CHUNKS_PER_PAGE
    tokens = chunks * TOKENS_PER_CHUNK
    billable = max(0, tokens - settings.FREE_TOKENS)
    cost = billable / 1_000_000 * settings.PRICE_PER_MILLION_TOKENS
    hours, minutes = divmod(round(pages * (delay + SECONDS_PER_PAGE_OVERHEAD) / 60), 60)
    crawl = f"{hours} h {minutes} min" if hours else f"{minutes} min"
    return (f"about {chunks:,} chunks, {tokens / 1_000_000:.1f}M tokens, "
            f"about {crawl} of fetching ({delay:g}s delay per page), about ${cost:,.2f} of {settings.EMBEDDING_MODEL} embeddings "
            f"(first {settings.FREE_TOKENS // 1_000_000}M tokens free per Voyage account)")


def write_inventory(fetcher: PoliteSession, robots: RobotsRules, scope: dict, out_path: str, log=print) -> Counter:
    """Write every page in the sitemap index for the scope's languages to a CSV. Fetches sitemaps only."""
    languages = scope["languages"]
    response = fetcher.get(SITEMAP_INDEX)
    response.raise_for_status()
    children, _ = parse_sitemap_entries(response.text)
    children = [c for c in children if language_of(c) in languages]
    rows, seen = [], set()
    for number, sitemap in enumerate(children, 1):
        section = sitemap.rsplit("/", 1)[-1].replace(".sitemap.xml", "")
        try:
            response = fetcher.get(sitemap)
            response.raise_for_status()
        except requests.RequestException as exc:
            log(f"[{number}/{len(children)}] failed {sitemap}: {exc}")
            continue
        _, entries = parse_sitemap_entries(response.text)
        for url, lastmod in entries:
            url = canonical_url(url)
            if url in seen:
                continue
            seen.add(url)
            path = urlparse(url).path
            rows.append({
                "url": url,
                "section": section,
                "subsection": "/".join(path.split("/")[2:4]).removesuffix(".html"),
                "lastmod": lastmod,
                "robots_allowed": robots.allowed(url),
                "in_scope": in_scope(url, scope["prefixes"], languages, scope.get("exclude", ())),
                "freshness": freshness.classify(url)["status"],
            })
        log(f"[{number}/{len(children)}] {len(entries):,} pages in {section}")
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["url"])
        writer.writeheader()
        writer.writerows(rows)
    return Counter(row["section"] for row in rows if row["robots_allowed"]), rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scope", default=str(SCOPE_FILE), help="Scope file with languages, sitemaps and prefixes. Default: scope.toml.")
    parser.add_argument("--sitemap", action="append", help="Sitemap URL (repeatable). Overrides scope.toml.")
    parser.add_argument("--all-sitemaps", action="store_true", help=f"Start from the full index at {SITEMAP_INDEX}.")
    parser.add_argument("--prefix", action="append", help="Path prefix to keep (repeatable). Overrides scope.toml.")
    parser.add_argument("--language", action="append", choices=["en", "fr"], help="Language to keep (repeatable). Overrides scope.toml.")
    parser.add_argument("--inventory", metavar="CSV", help="Write every page in the sitemaps for the scope's languages to CSV, with robots.txt and scope columns, then stop. Fetches sitemaps only.")
    parser.add_argument("--max-pages", type=int, default=None, help="Stop after this many pages.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between page requests (robots.txt Crawl-delay wins if larger).")
    parser.add_argument("--embed-batch", type=int, default=settings.EMBED_BATCH, help=f"Chunks per embedding request (default {settings.EMBED_BATCH}). Free tier without a payment method: 5.")
    parser.add_argument("--embed-pause", type=float, default=settings.EMBED_PAUSE, help=f"Seconds between embedding requests (default {settings.EMBED_PAUSE:g}). Free tier without a payment method: 21.")
    parser.add_argument("--rebuild", action="store_true", help="Delete the collection first, including chunks from the old crawler.")
    parser.add_argument("--prune", action="store_true", help="Delete stored pages that are no longer selected.")
    parser.add_argument("--dry-run", action="store_true", help="List the pages that would be indexed and stop.")
    parser.add_argument("--retag", action="store_true", help="Only add freshness tags to chunks already stored (no fetching, no embedding).")
    return parser


def _open_store(rebuild: bool):
    """The collection for settings.EMBEDDING_MODEL; refuses one filled by another model."""
    return settings.open_vector_store(rebuild=rebuild)


def main(argv=None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    scope = load_scope(Path(args.scope))
    if args.language:
        scope["languages"] = args.language
    if args.prefix:
        scope["prefixes"] = args.prefix
    if args.sitemap:
        scope["sitemaps"] = args.sitemap
    prefixes = scope["prefixes"]

    if args.retag:
        index = Index(_open_store(rebuild=False))
        counts = retag(index)
        print(" ".join(f"{key}={value}" for key, value in counts.items()) + " pages tagged; nothing re-embedded")
        return 0

    def log(message: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)

    fetcher = PoliteSession(delay=args.delay, log=log)
    robots_response = fetcher.get(ROBOTS_URL)
    robots = RobotsRules.parse(robots_response.text if robots_response.ok else "")
    if robots.crawl_delay and robots.crawl_delay > fetcher.delay:
        fetcher.delay = robots.crawl_delay

    if args.inventory:
        sections, rows = write_inventory(fetcher, robots, scope, args.inventory)
        allowed = sum(sections.values())
        chosen = sum(1 for row in rows if row["robots_allowed"] and row["in_scope"])
        print(f"\n{len(rows):,} pages in {len(sections)} sections; {allowed:,} allowed by robots.txt. Wrote {args.inventory}")
        for section, count in sections.most_common(25):
            print(f"  {count:>7,}  {section}")
        print(f"\nIn scope.toml: {chosen:,} pages, {estimate(chosen, fetcher.delay)}")
        print(f"All allowed pages: {allowed:,} pages, {estimate(allowed, fetcher.delay)}")
        return 0

    sitemaps = [SITEMAP_INDEX] if args.all_sitemaps else scope["sitemaps"]
    lastmods = collect_entries(fetcher, sitemaps)
    urls, blocked = select_pages(list(lastmods), prefixes, robots, args.max_pages, scope["languages"], scope.get("exclude", ()))
    print(f"{len(urls)} pages selected ({sum(language_of(u) == 'en' for u in urls)} English, "
          f"{sum(language_of(u) == 'fr' for u in urls)} French); {len(blocked)} skipped by robots.txt")
    print(f"Estimate: {estimate(len(urls), fetcher.delay)}")
    for url in blocked:
        print(f"  robots.txt disallows {url}")
    if args.dry_run:
        for url in urls:
            print(url)
        return 0

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    index = Index(_open_store(rebuild=args.rebuild))

    if args.prune:
        selected = set(urls)
        for source in list(index.stored_pages()):
            if source not in selected:
                print(f"pruned {index.delete_page(source)} chunks from {source}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    stats = ingest(urls, index, fetcher, splitter, args.embed_batch, args.embed_pause, log=log, lastmods=lastmods)
    print(" ".join(f"{key}={value}" for key, value in stats.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
