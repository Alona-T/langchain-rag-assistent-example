"""Offline tests for index_report.py.  Run with:  python -m pytest tests -q"""

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import index_report as rep  # noqa: E402
import settings  # noqa: E402

SCOPE = {"languages": ["en"], "prefixes": ["/en/services/benefits/", "/en/revenue-agency/services/tax/"], "exclude": ["/news/"]}
DENTAL = "https://www.canada.ca/en/services/benefits/dental/dental-care-plan.html"
OLD = "https://www.canada.ca/en/services/benefits/dental/dental-care-plan/guide/previous-version.html"
TAX = "https://www.canada.ca/en/revenue-agency/services/tax/individuals.html"
HEALTH = "https://www.canada.ca/en/health-canada/services/food-guide.html"


def collection(tmp_path, page_size=2):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    col = client.create_collection("report", metadata={"embedding_model": settings.EMBEDDING_MODEL})
    rows = [
        (DENTAL + "?utm_source=x", {"title": "Canadian Dental Care Plan", "author": "ESDC", "status": "current", "lastmod": "2026-08-28"}),
        (DENTAL, {"title": "Canadian Dental Care Plan", "author": "ESDC", "status": "current", "lastmod": "2026-08-28"}),
        (OLD, {"author": "ESDC", "status": "previous_version", "lastmod": "2026-03-31"}),
        (TAX, {"author": "Canada Revenue Agency", "status": "current", "lastmod": "2026-11-01"}),
        (HEALTH, {"status": "current"}),
    ]
    col.add(ids=[f"c{i}" for i in range(len(rows))], embeddings=[[0.1, 0.2]] * len(rows),
            documents=["x" * 425] * len(rows), metadatas=[{"source": s, **m} for s, m in rows])
    rep.READ_PAGE = page_size
    return col


def test_pages_are_grouped_by_canonical_url_across_read_pages(tmp_path):
    pages = rep.read_pages(collection(tmp_path))
    assert set(pages) == {DENTAL, OLD, TAX, HEALTH}
    assert pages[DENTAL]["chunks"] == 2 and pages[DENTAL]["title"] == "Canadian Dental Care Plan"


def test_report_totals_topics_and_freshness(tmp_path):
    pages = rep.read_pages(collection(tmp_path))
    text = rep.build_report(pages, {}, SCOPE, "report", today=date(2026, 11, 28))
    assert "| Pages | 4 |" in text
    assert "| Pages in the current scope (`scope.toml`) | 3 |" in text
    assert "| Chunks | 5 |" in text
    assert "| Embedded tokens (estimate) | 500 |" in text
    assert "| Dental care plan | 2 | 3 |" in text
    assert "| Taxes and CRA account | 1 | 1 |" in text
    assert "| Other | 1 | 1 |" in text
    assert "| Previous version (kept, ranked after current) | 1 |" in text
    assert "| Not recorded yet | 1 |" in text
    assert "between 2026-03-31 and 2026-11-01" in text
    assert "## Indexing runs" not in text


def test_logs_count_retries_and_skip_stopped_time(tmp_path):
    log = tmp_path / "ingest-test.log"
    log.write_text("\n".join([
        "23:59:00 [1/3] 4 chunks from https://www.canada.ca/en/a.html",
        "23:59:30 canada.ca: ReadTimeout on https://www.canada.ca/en/b.html; waiting 30s before retry 1 of 6",
        "00:00:10 [2/3] unchanged https://www.canada.ca/en/b.html",
        "00:00:20 [3/3] no answer from https://www.canada.ca/en/c.html; moving on, will retry it at the end",
        "00:00:40 [3/3] failed https://www.canada.ca/en/c.html: timeout",
        "09:00:00 [1/3] unchanged https://www.canada.ca/en/a.html",  # restarted next morning
    ]))
    stats = rep.read_logs([log])
    assert stats["pages_logged"] == 3 and stats["retries"] == 1 and stats["retry_wait_s"] == 30
    assert stats["set_aside"] == 1 and stats["failed_or_skipped"] == 1
    assert stats["active_s"] == 100  # the overnight gap is not counted
