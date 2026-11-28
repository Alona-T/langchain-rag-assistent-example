"""Offline tests for freshness tagging, ranking and the --retag backfill.

Run with:  python -m pytest tests -q
"""

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import freshness  # noqa: E402
import ingest_sitemap as ing  # noqa: E402

GUIDE = "https://www.canada.ca/en/services/benefits/dental/dental-care-plan/guide.html"
OLD_GUIDE = "https://www.canada.ca/en/services/benefits/dental/dental-care-plan/guide/previous-version.html"
OLD_GUIDE_FR = "https://www.canada.ca/fr/services/prestations/dentaire/regime-soins-dentaires/guide/version-precedente.html"

# Opening and closing text of the two live pages (checked 2026-11-27).
GUIDE_TEXT = "Canadian Dental Care Plan - Dental Benefits Guide\nEffective date: April 1, 2026\nThis guide provides ...\nPage details\n2026-08-28"
OLD_TEXT = "Canadian Dental Care Plan - Dental Benefits Guide\nEffective date: December 7, 2025\nThis guide provides ...\nPage details\n2026-03-31"


class Doc:
    def __init__(self, text, **metadata):
        self.page_content, self.metadata = text, metadata


# ---------------------------------------------------------------- classify


def test_previous_version_page_is_tagged_from_its_url():
    meta = freshness.classify(OLD_GUIDE, OLD_TEXT)
    assert meta == {
        "status": "previous_version",
        "effective_date": "December 7, 2025",
        "date_modified": "2026-03-31",
        "superseded_by": GUIDE,
    }


def test_current_page():
    meta = freshness.classify(GUIDE, GUIDE_TEXT, date_modified="2026-08-28")
    assert meta["status"] == "current" and meta["effective_date"] == "April 1, 2026"
    assert "superseded_by" not in meta


def test_french_previous_version_and_effective_date():
    meta = freshness.classify(OLD_GUIDE_FR, "Date d'entrée en vigueur : 7 décembre 2025")
    assert meta["status"] == "previous_version"
    assert meta["effective_date"] == "7 décembre 2025"
    assert meta["superseded_by"].endswith("/regime-soins-dentaires/guide.html")


@pytest.mark.parametrize(
    "text",
    ["This page has been archived on the Web. Information identified as archived ...",
     "Cette page a été archivée dans le Web."],
)
def test_archived_banner(text):
    assert freshness.classify("https://www.canada.ca/en/services/benefits/x.html", text)["status"] == "archived"


def test_archive_url_segment():
    assert freshness.classify("https://www.canada.ca/en/services/benefits/archive/2019.html")["status"] == "archived"


def test_words_like_old_age_security_are_not_old():
    url = "https://www.canada.ca/en/services/benefits/publicpensions/old-age-security.html"
    assert freshness.classify(url)["status"] == "current"


# ---------------------------------------------------------------- ranking


def hits(*rows):
    return [(Doc(text, **meta), distance) for text, meta, distance in rows]


def test_current_beats_slightly_closer_previous_version():
    chosen = freshness.rank_current_first(
        hits(("old guide: effective December 7, 2025", {"status": "previous_version"}, 0.40),
             ("guide: effective April 1, 2026", {"status": "current"}, 0.45)),
        k=1, max_distance=1.0)
    assert chosen[0].page_content.startswith("guide:")


def test_previous_version_still_used_when_much_closer():
    chosen = freshness.rank_current_first(
        hits(("old rules", {"status": "previous_version"}, 0.20),
             ("loosely related", {"status": "current"}, 0.60)),
        k=1, max_distance=1.0)
    assert chosen[0].page_content == "old rules"


def test_at_most_one_older_chunk_and_current_listed_first():
    chosen = freshness.rank_current_first(
        hits(("old a", {"status": "previous_version"}, 0.10),
             ("old b", {"status": "archived"}, 0.11),
             ("new a", {"status": "current"}, 0.50),
             ("new b", {"status": "current"}, 0.55)),
        k=3, max_distance=1.0)
    assert [d.page_content for d in chosen] == ["new a", "new b", "old a"]


def test_untagged_chunks_count_as_current_and_cutoff_applies():
    chosen = freshness.rank_current_first(
        hits(("legacy", {}, 0.30), ("far", {"status": "current"}, 1.20), ("legacy", {}, 0.31)),
        k=3, max_distance=1.0)
    assert [d.page_content for d in chosen] == ["legacy"]


def test_labels():
    assert freshness.label({"status": "current", "effective_date": "April 1, 2026"}) == "[CURRENT page; effective April 1, 2026]"
    old = freshness.label(freshness.classify(OLD_GUIDE, OLD_TEXT))
    assert old.startswith("[PREVIOUS VERSION, no longer in effect; effective December 7, 2025")
    assert GUIDE in old


# ---------------------------------------------------------------- ingest and backfill


class CountingEmbedding:
    def __init__(self):
        from langchain_core.embeddings import DeterministicFakeEmbedding

        self.inner, self.calls = DeterministicFakeEmbedding(size=16), 0

    def embed_documents(self, texts):
        self.calls += len(texts)
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


@pytest.fixture
def store(tmp_path):
    from langchain_community.vectorstores import Chroma

    embedding = CountingEmbedding()
    store = Chroma(collection_name="freshness", embedding_function=embedding, persist_directory=str(tmp_path / "db"))
    store.counter = embedding
    return store


@pytest.fixture
def splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)


def page(text, modified):
    body = "".join(f"<p>{line}</p>" for line in text.split("\n"))
    return f'<html><head><meta name="dcterms.modified" content="{modified}"></head><main>{body}</main></html>'


class Fetcher:
    def __init__(self, pages):
        self.pages = pages

    def get(self, url):
        class R:
            pass

        r = R()
        r.url, r.status_code, r.text = url, 200, self.pages[url]
        return r


def test_ingest_tags_chunks(store, splitter):
    pages = {GUIDE: page(GUIDE_TEXT, "2026-08-28"), OLD_GUIDE: page(OLD_TEXT, "2026-03-31")}
    ing.ingest(list(pages), ing.Index(store), Fetcher(pages), splitter, embed_pause=0, log=lambda *_: None)
    metas = {m["source"]: m for m in store._collection.get(include=["metadatas"])["metadatas"]}
    assert metas[GUIDE]["status"] == "current" and metas[GUIDE]["date_modified"] == "2026-08-28"
    assert metas[OLD_GUIDE]["status"] == "previous_version" and metas[OLD_GUIDE]["superseded_by"] == GUIDE


def test_rerun_tags_untagged_unchanged_pages_without_reembedding(store, splitter):
    pages = {OLD_GUIDE: page(OLD_TEXT, "2026-03-31")}
    index = ing.Index(store)
    ing.ingest(list(pages), index, Fetcher(pages), splitter, embed_pause=0, log=lambda *_: None)
    # Simulate chunks stored before tagging existed (Chroma's update merges keys, so re-add them).
    data = store._collection.get(include=["metadatas", "documents"])
    bare = [{k: v for k, v in m.items() if k not in ("status", "effective_date", "date_modified", "superseded_by")}
            for m in data["metadatas"]]
    store._collection.delete(ids=data["ids"])
    store.add_texts(data["documents"], metadatas=bare, ids=data["ids"])
    before = store.counter.calls

    stats = ing.ingest(list(pages), index, Fetcher(pages), splitter, embed_pause=0, log=lambda *_: None)
    assert stats["unchanged_pages"] == 1 and stats["retagged_pages"] == 1 and stats["chunks_added"] == 0
    assert store.counter.calls == before
    assert store._collection.get(include=["metadatas"])["metadatas"][0]["status"] == "previous_version"


def test_retag_backfills_offline_without_reembedding(store):
    store.add_texts([GUIDE_TEXT, OLD_TEXT], metadatas=[{"source": GUIDE}, {"source": OLD_GUIDE + "?utm_source=x"}], ids=["a", "b"])
    before = store.counter.calls
    counts = ing.retag(ing.Index(store), log=lambda *_: None)
    assert counts == {"current": 1, "previous_version": 1, "archived": 0}
    assert store.counter.calls == before
    metas = dict(zip(*[store._collection.get(include=["metadatas"])[k] for k in ("ids", "metadatas")]))
    assert metas["a"]["status"] == "current" and metas["a"]["date_modified"] == "2026-08-28"
    assert metas["b"]["status"] == "previous_version" and metas["b"]["effective_date"] == "December 7, 2025"


def test_current_pages_are_indexed_before_their_previous_versions():
    robots = ing.RobotsRules.parse("")
    kept, _ = ing.select_pages([OLD_GUIDE, GUIDE], ["/en/services/benefits/"], robots, max_pages=1)
    assert kept == [GUIDE]


# ---------------------------------------------------------------- eval cases file


def test_freshness_eval_cases_are_well_formed():
    rows = list(csv.DictReader(open(ROOT / "evals" / "freshness_cases.csv", encoding="utf-8")))
    assert len(rows) >= 5
    for row in rows:
        assert row["expected"] in {"answer", "refuse"}
        assert row["expected_sources"].startswith("/")
        assert row["must_contain"] or row["must_not_contain"]
