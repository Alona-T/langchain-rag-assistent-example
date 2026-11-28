"""Tell current canada.ca pages from older versions, and rank current ones first.

Older pages stay in the index, because they can still help (for example, "what
did the dental guide cover before April?"). Each chunk is tagged with:

    status          "current", "previous_version" or "archived"
    effective_date  "Effective date: ..." from the page, if it has one
    date_modified   the page's last-modified date (YYYY-MM-DD), if known
    superseded_by   for a previous version, the URL of the page that replaced it

canada.ca marks older pages in two ways, both handled here:
- a "previous version" page, such as
  /en/services/benefits/dental/dental-care-plan/guide/previous-version.html
  (French: .../guide/version-precedente.html). These carry no banner; the URL
  and an older "Effective date" are the only signs.
- archived pages, with the banner "This page has been archived on the Web"
  (French: "Cette page a été archivée dans le Web").
"""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

CURRENT = "current"
PREVIOUS = "previous_version"
ARCHIVED = "archived"

_PREVIOUS_SEGMENTS = ("previous-version", "version-precedente", "previous-versions", "versions-precedentes")
_ARCHIVE_SEGMENTS = ("archive", "archives", "archived", "archivee", "archivees")
_ARCHIVED_BANNERS = (
    "this page has been archived",
    "archived content",
    "archived information",
    "cette page a été archivée",
    "contenu archivé",
    "information archivée",
)
_EFFECTIVE = re.compile(
    r"(?:Effective date|Date d[’']entrée en vigueur)\s*:?\s*"
    r"([0-9]{1,2}(?:er)?\s+\w+\s+[0-9]{4}|\w+\s+[0-9]{1,2},\s*[0-9]{4}|[0-9]{4}-[0-9]{2}-[0-9]{2})",
    re.IGNORECASE,
)
_MODIFIED = re.compile(
    r"(?:Date modified|Date de modification|Page details|Détails de la page)\s*:?\s*([0-9]{4}-[0-9]{2}-[0-9]{2})",
    re.IGNORECASE,
)


def _segments(url: str) -> list[str]:
    path = urlparse(url).path.lower()
    return [re.sub(r"\.html?$", "", part) for part in path.split("/") if part]


def classify(url: str, text: str = "", date_modified: str | None = None) -> dict:
    """Freshness metadata for one page, from its URL and main text."""
    segments = _segments(url)
    flat = " ".join(text.split()).lower()
    if any(seg in _PREVIOUS_SEGMENTS for seg in segments):
        status = PREVIOUS
    elif any(seg in _ARCHIVE_SEGMENTS for seg in segments) or any(b in flat for b in _ARCHIVED_BANNERS):
        status = ARCHIVED
    else:
        status = CURRENT

    meta = {"status": status}
    effective = _EFFECTIVE.search(text)
    if effective:
        meta["effective_date"] = " ".join(effective.group(1).split())
    if not date_modified:
        found = _MODIFIED.findall(text)
        date_modified = found[-1] if found else None
    if date_modified:
        meta["date_modified"] = date_modified[:10]
    if status == PREVIOUS:
        parsed = urlparse(url)
        parent = parsed.path.rsplit("/", 1)[0] + ".html"
        meta["superseded_by"] = urlunparse((parsed.scheme, parsed.netloc, parent, "", "", ""))
    return meta


def is_current(meta: dict | None) -> bool:
    """Chunks indexed before tagging have no status; treat them as current."""
    return (meta or {}).get("status", CURRENT) == CURRENT


# How much farther away an older chunk is treated as being, in cosine distance.
# A previous version only outranks a current chunk when it is clearly closer.
OLDER_PENALTY = 0.15
# At most this many older chunks go to the model, so current text dominates.
MAX_OLDER = 1


def rank_current_first(hits, k: int, max_distance: float, penalty: float = OLDER_PENALTY, max_older: int = MAX_OLDER):
    """Pick k chunks from (doc, distance) hits: close enough, no copies, current pages first.

    Older chunks are kept, but each counts `penalty` farther away and at most
    `max_older` of them are used.
    """
    candidates = []
    seen = set()
    for doc, distance in hits:
        if distance > max_distance:
            continue
        text = " ".join(doc.page_content.split())
        if not text or text in seen:
            continue
        seen.add(text)
        current = is_current(doc.metadata)
        candidates.append((distance + (0 if current else penalty), current, doc))
    candidates.sort(key=lambda item: item[0])

    chosen, older = [], 0
    for _, current, doc in candidates:
        if not current:
            if older >= max_older:
                continue
            older += 1
        chosen.append(doc)
        if len(chosen) == k:
            break
    # Current text first in the prompt, whatever the scores.
    chosen.sort(key=lambda doc: not is_current(doc.metadata))
    return chosen


def label(meta: dict | None) -> str:
    """One-line header for a chunk in the prompt."""
    meta = meta or {}
    parts = []
    status = meta.get("status", CURRENT)
    if status == PREVIOUS:
        parts.append("PREVIOUS VERSION, no longer in effect")
    elif status == ARCHIVED:
        parts.append("ARCHIVED page, may be out of date")
    else:
        parts.append("CURRENT page")
    if meta.get("effective_date"):
        parts.append(f"effective {meta['effective_date']}")
    if meta.get("date_modified"):
        parts.append(f"updated {meta['date_modified']}")
    if meta.get("superseded_by"):
        parts.append(f"replaced by {meta['superseded_by']}")
    return "[" + "; ".join(parts) + "]"
