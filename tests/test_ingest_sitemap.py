"""Offline tests for ingest_sitemap.py: no network and no API keys.

Run with:  python -m pytest tests -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ingest_sitemap as ing  # noqa: E402

# Excerpt of https://www.canada.ca/robots.txt (checked 2026-11-27).
ROBOTS = """#Government of Canada / Gouvernement du Canada
User-agent: *
Disallow: /content/dam/cra-arc/formspubs/
Disallow: /en/sr/srb.html
Disallow: /en/*/search.html
Disallow: /fr/*/rechercher.html
Disallow: /en/*/menu/footer.html
Disallow: /*/_jcr_content/par*
Disallow: /en/service-canada/
Disallow: /fr/service-canada/
"""

INDEX_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>https://www.canada.ca/en/services.sitemap.xml</loc></sitemap>
</sitemapindex>"""

PAGES_XML = """<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<url><loc>https://www.canada.ca/en/services/benefits/ei/ei-sickness.html</loc></url>
<url><loc>https://www.canada.ca/fr/services/prestations/ae/assurance-emploi-maladie.html</loc></url>
<url><loc>https://www.canada.ca/en/services/benefits/ei/ei-sickness.html?utm_source=x</loc></url>
<url><loc>https://www.canada.ca/en/services/benefits/search.html</loc></url>
<url><loc>https://www.canada.ca/en/services/environment.html</loc></url>
<url><loc>https://www.canada.ca/en/services/benefits/guide.pdf</loc></url>
</urlset>"""


@pytest.fixture
def robots():
    return ing.RobotsRules.parse(ROBOTS)


# ---------------------------------------------------------------- robots.txt


@pytest.mark.parametrize(
    "url, allowed",
    [
        ("https://www.canada.ca/en/services/benefits/ei.html", True),
        ("https://www.canada.ca/en/service-canada/office.html", False),
        ("https://www.canada.ca/fr/service-canada/bureau.html", False),
        ("https://www.canada.ca/en/services/benefits/search.html", False),  # wildcard rule
        ("https://www.canada.ca/fr/services/rechercher.html", False),
        ("https://www.canada.ca/en/x/_jcr_content/par1.html", False),
        ("https://www.canada.ca/en/sr/srb.html", False),
        ("https://www.canada.ca/en/employment-social-development/corporate/service-canada.html", True),
    ],
)
def test_robots_rules_including_wildcards(robots, url, allowed):
    assert robots.allowed(url) is allowed


@pytest.mark.skipif(sys.version_info >= (3, 13), reason="robotparser learned wildcards in Python 3.13")
def test_stdlib_robotparser_misses_wildcards_before_313():
    """Documents why the script has its own matcher."""
    from urllib.robotparser import RobotFileParser

    parser = RobotFileParser()
    parser.parse(ROBOTS.splitlines())
    assert parser.can_fetch("*", "https://www.canada.ca/en/services/benefits/search.html")


def test_robots_allow_beats_shorter_disallow():
    rules = ing.RobotsRules.parse("User-agent: *\nDisallow: /en/\nAllow: /en/services/\nCrawl-delay: 2")
    assert rules.allowed("https://www.canada.ca/en/services/a.html")
    assert not rules.allowed("https://www.canada.ca/en/news.html")
    assert rules.crawl_delay == 2


# ---------------------------------------------------------------- sitemaps and selection


def test_parse_sitemap_index_and_urlset():
    children, pages = ing.parse_sitemap(INDEX_XML)
    assert children == ["https://www.canada.ca/en/services.sitemap.xml"] and pages == []
    children, pages = ing.parse_sitemap(PAGES_XML)
    assert children == [] and len(pages) == 6


def test_select_pages_filters_dedupes_and_respects_robots(robots):
    _, pages = ing.parse_sitemap(PAGES_XML)
    kept, blocked = ing.select_pages(pages, ["/en/services/benefits/", "/fr/services/prestations/"], robots)
    assert kept == [
        "https://www.canada.ca/en/services/benefits/ei/ei-sickness.html",
        "https://www.canada.ca/fr/services/prestations/ae/assurance-emploi-maladie.html",
    ]
    assert blocked == ["https://www.canada.ca/en/services/benefits/search.html"]


def test_canonical_url_drops_tracking():
    assert (
        ing.canonical_url("https://WWW.canada.ca/en/a.html?utm_source=x#top")
        == "https://www.canada.ca/en/a.html"
    )


def test_language_of():
    assert ing.language_of("https://www.canada.ca/fr/services/prestations.html") == "fr"
    assert ing.language_of("https://www.canada.ca/en/services/benefits.html") == "en"


# ---------------------------------------------------------------- ingest end to end (fake web, real Chroma)


class FakeResponse:
    def __init__(self, url, text, status=200):
        self.url, self.text, self.status_code = url, text, status
        self.ok = status == 200

    def raise_for_status(self):
        if not self.ok:
            raise ing.requests.HTTPError(self.status_code)


class FakeFetcher:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        if url not in self.pages:
            return FakeResponse(url, "", 404)
        return FakeResponse(url, self.pages[url])


def html(body):
    return f"<html><nav>Menu</nav><main>{body}</main><footer>Footer</footer></html>"


SICK = "https://www.canada.ca/en/services/benefits/ei/ei-sickness.html"
MALADIE = "https://www.canada.ca/fr/services/prestations/ae/assurance-emploi-maladie.html"
SHARED = "Report a problem or mistake on this page. " * 4


@pytest.fixture
def index(tmp_path):
    from langchain_community.vectorstores import Chroma
    from langchain_core.embeddings import DeterministicFakeEmbedding

    store = Chroma(
        collection_name="test",
        embedding_function=DeterministicFakeEmbedding(size=16),
        persist_directory=str(tmp_path / "db"),
    )
    return ing.Index(store)


@pytest.fixture
def splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(chunk_size=170, chunk_overlap=0)


def run(index, splitter, pages):
    return ing.ingest(list(pages), index, FakeFetcher(pages), splitter, embed_batch=2, embed_pause=0, log=lambda *_: None)


def count(index):
    return index.collection.count()


def test_ingest_stores_main_text_with_metadata(index, splitter):
    pages = {SICK: html("<p>EI sickness benefits give up to 26 weeks.</p>"),
             MALADIE: html("<p>Les prestations de maladie offrent 26 semaines.</p>")}
    stats = run(index, splitter, pages)
    assert stats["added_pages"] == 2 and stats["failed_pages"] == 0
    data = index.collection.get(include=["metadatas", "documents"])
    assert {m["language"] for m in data["metadatas"]} == {"en", "fr"}
    assert not any("Menu" in d or "Footer" in d for d in data["documents"])


def test_rerun_is_idempotent(index, splitter):
    pages = {SICK: html("<p>EI sickness benefits give up to 26 weeks.</p>")}
    run(index, splitter, pages)
    before = count(index)
    stats = run(index, splitter, pages)
    assert stats["unchanged_pages"] == 1 and stats["chunks_added"] == 0
    assert count(index) == before


def test_changed_page_is_replaced_not_duplicated(index, splitter):
    run(index, splitter, {SICK: html("<p>Up to 15 weeks.</p>")})
    stats = run(index, splitter, {SICK: html("<p>Up to 26 weeks.</p>")})
    assert stats["updated_pages"] == 1
    docs = index.collection.get()["documents"]
    assert docs == ["Up to 26 weeks."]


def test_duplicate_chunk_text_across_pages_is_stored_once(index, splitter):
    pages = {SICK: html(f"<p>Sickness benefits: 26 weeks.</p><p>{SHARED}</p>"),
             MALADIE: html(f"<p>Maladie : 26 semaines.</p><p>{SHARED}</p>")}
    stats = run(index, splitter, pages)
    docs = index.collection.get()["documents"]
    assert stats["duplicate_chunks_skipped"] >= 1
    assert len(docs) == len(set(" ".join(d.split()) for d in docs))


def test_legacy_utm_chunks_are_replaced(index, splitter):
    index.store.add_texts(["old crawl text"], metadatas=[{"source": SICK + "?utm_source=feature"}], ids=["legacy-1"])
    stats = run(index, splitter, {SICK: html("<p>New text.</p>")})
    assert stats["updated_pages"] == 1 and stats["chunks_deleted"] == 1
    assert index.collection.get()["documents"] == ["New text."]


def test_missing_and_error_pages_are_skipped(index, splitter):
    fetcher = FakeFetcher({})
    stats = ing.ingest([SICK], index, fetcher, splitter, embed_pause=0, log=lambda *_: None)
    assert stats["failed_pages"] == 1 and count(index) == 0


def test_voyage_rate_limit_is_retried(index, splitter, monkeypatch):
    sleeps = []
    monkeypatch.setattr(ing.time, "sleep", sleeps.append)
    real = index.store.add_texts
    calls = {"n": 0}

    def flaky(texts, metadatas=None, ids=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise type("RateLimitError", (Exception,), {})("limited")
        return real(texts, metadatas=metadatas, ids=ids, **kwargs)

    index.store.add_texts = flaky
    pages = {SICK: html("<p>EI sickness benefits give up to 26 weeks.</p>")}
    stats = ing.ingest(list(pages), index, FakeFetcher(pages), splitter, embed_batch=2, embed_pause=21, log=lambda *_: None)
    assert calls["n"] == 2
    assert 21 in sleeps
    assert stats["chunks_added"] >= 1
    assert count(index) == stats["chunks_added"]


def test_polite_session_waits_between_requests(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ing.time, "sleep", sleeps.append)

    class Session:
        headers = {}

        def get(self, url, timeout):
            return FakeResponse(url, "")

    fetcher = ing.PoliteSession(delay=1.0, session=Session())
    fetcher.get("a")
    fetcher.get("b")
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 1.0


# ---------------------------------------------------------------- scope and inventory


def test_scope_file_lists_top_task_pages():
    scope = ing.load_scope()
    assert scope["languages"] == ["en"]
    assert len(scope["sitemaps"]) == 6
    assert "https://www.canada.ca/en/revenue-agency.sitemap.xml" in scope["sitemaps"]
    for url in ["/en/immigration-refugees-citizenship/services/visit-canada/eta.html",
                "/en/services/benefits/dental/dental-care-plan.html",
                "/en/employment-social-development/services/sin.html",
                "/en/revenue-agency/services/e-services/cra-login-services.html"]:
        assert ing.in_scope("https://www.canada.ca" + url, scope["prefixes"], scope["languages"], scope["exclude"]), url
    for url in ["/en/health-canada/services/food-guide.html",
                "/en/revenue-agency/services/forms-publications/tax-guides.html",
                "/en/immigration-refugees-citizenship/corporate/reports.html"]:
        assert not ing.in_scope("https://www.canada.ca" + url, scope["prefixes"], scope["languages"], scope["exclude"]), url
    assert not any("/fr/" in s for s in scope["sitemaps"])


def test_sections_do_not_swallow_similar_names(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('languages = ["en"]\nsections = ["immigration-refugee"]\nexclude = ["/news/"]\n')
    scope = ing.load_scope(path)
    assert ing.in_scope("https://www.canada.ca/en/immigration-refugee/website-outage.html", scope["prefixes"])
    assert not ing.in_scope("https://www.canada.ca/en/immigration-refugees-citizenship/services.html", scope["prefixes"])
    assert not ing.in_scope("https://www.canada.ca/en/immigration-refugee/news/2026/x.html", scope["prefixes"],
                            scope["languages"], scope["exclude"])


def test_language_filter_drops_french(robots):
    _, pages = ing.parse_sitemap(PAGES_XML)
    kept, _ = ing.select_pages(pages, ["/en/services/benefits/", "/fr/services/prestations/"], robots, languages=["en"])
    assert kept == ["https://www.canada.ca/en/services/benefits/ei/ei-sickness.html"]


def test_parse_sitemap_entries_reads_lastmod():
    xml = """<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <url><loc>https://www.canada.ca/en/a.html</loc><lastmod>2026-11-12T14:22:38.301-05:00</lastmod></url>
    <url><loc>https://www.canada.ca/en/b.html</loc></url></urlset>"""
    assert ing.parse_sitemap_entries(xml) == ([], [("https://www.canada.ca/en/a.html", "2026-11-12"),
                                                  ("https://www.canada.ca/en/b.html", "")])


def test_inventory_writes_every_page_with_flags(tmp_path, robots):
    index_xml = """<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <sitemap><loc>https://www.canada.ca/en/services.sitemap.xml</loc></sitemap>
    <sitemap><loc>https://www.canada.ca/fr/services.sitemap.xml</loc></sitemap></sitemapindex>"""
    fetcher = FakeFetcher({ing.SITEMAP_INDEX: index_xml, "https://www.canada.ca/en/services.sitemap.xml": PAGES_XML})
    out = tmp_path / "pages.csv"
    scope = {"languages": ["en"], "prefixes": ["/en/services/benefits/"], "sitemaps": []}
    sections, rows = ing.write_inventory(fetcher, robots, scope, str(out), log=lambda *_: None)
    assert "https://www.canada.ca/fr/services.sitemap.xml" not in fetcher.calls
    by_url = {r["url"]: r for r in rows}
    assert by_url["https://www.canada.ca/en/services/benefits/search.html"]["robots_allowed"] is False
    assert by_url["https://www.canada.ca/en/services/environment.html"]["in_scope"] is False
    assert by_url["https://www.canada.ca/en/services/benefits/ei/ei-sickness.html"]["in_scope"] is True
    assert out.read_text().splitlines()[0] == "url,section,subsection,lastmod,robots_allowed,in_scope,freshness"


def test_estimate_mentions_time_and_cost():
    small = ing.estimate(1000)  # 31,000 chunks, 6.2M tokens: inside the free tokens
    assert "31,000 chunks" in small and "33 min" in small and "$0.00" in small
    big = ing.estimate(55405)  # about 343.5M tokens, 143.5M billable at $0.12/M
    assert "30 h 47 min" in big and "$17.2" in big and "voyage-4-large" in big


def test_unchanged_lastmod_skips_fetch(tmp_path, splitter):
    from langchain_community.vectorstores import Chroma
    from langchain_core.embeddings import DeterministicFakeEmbedding

    store = Chroma(collection_name="lastmod", embedding_function=DeterministicFakeEmbedding(size=16),
                   persist_directory=str(tmp_path / "db"))
    index = ing.Index(store)
    pages = {SICK: html("<p>EI sickness benefits give up to 26 weeks.</p>")}
    ing.ingest([SICK], index, FakeFetcher(pages), splitter, embed_pause=0, log=lambda *_: None,
               lastmods={SICK: "2026-10-22"})
    fetcher = FakeFetcher(pages)
    stats = ing.ingest([SICK], index, fetcher, splitter, embed_pause=0, log=lambda *_: None,
                       lastmods={SICK: "2026-10-22"})
    assert fetcher.calls == [] and stats["skipped_by_lastmod"] == 1
    fetcher = FakeFetcher(pages)
    stats = ing.ingest([SICK], index, fetcher, splitter, embed_pause=0, log=lambda *_: None,
                       lastmods={SICK: "2026-11-30"})
    assert fetcher.calls == [SICK] and stats["unchanged_pages"] == 1 and stats["chunks_added"] == 0
    assert store._collection.get(include=["metadatas"])["metadatas"][0]["lastmod"] == "2026-11-30"


# ---------------------------------------------------------------- backoff when canada.ca stops answering


class FlakySession:
    """Times out `failures` times, then answers."""

    def __init__(self, failures, status=200):
        self.headers, self.failures, self.calls, self.status = {}, failures, 0, status

    def get(self, url, timeout):
        self.calls += 1
        if self.calls <= self.failures:
            raise ing.requests.ReadTimeout("Read timed out")
        return FakeResponse(url, "<main>ok</main>", self.status)


def test_timeouts_back_off_and_retry_same_page(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ing.time, "sleep", sleeps.append)
    session = FlakySession(failures=2)
    fetcher = ing.PoliteSession(delay=0, session=session, backoff=(30, 60, 120), log=lambda *_: None)
    response = fetcher.get("https://www.canada.ca/en/a.html")
    assert response.status_code == 200 and session.calls == 3
    assert [s for s in sleeps if s >= 30] == [30, 60] and fetcher.waited == 90


def test_gives_up_after_backoff_runs_out(monkeypatch):
    monkeypatch.setattr(ing.time, "sleep", lambda s: None)
    session = FlakySession(failures=99)
    fetcher = ing.PoliteSession(delay=0, session=session, backoff=(1, 2), log=lambda *_: None)
    with pytest.raises(ing.requests.ReadTimeout):
        fetcher.get("https://www.canada.ca/en/a.html")
    assert session.calls == 3


def test_retry_after_header_is_respected(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ing.time, "sleep", sleeps.append)

    class Throttled:
        headers = {}
        calls = 0

        def get(self, url, timeout):
            Throttled.calls += 1
            r = FakeResponse(url, "", 429 if Throttled.calls == 1 else 200)
            r.headers = {"Retry-After": "90"} if Throttled.calls == 1 else {}
            return r

    fetcher = ing.PoliteSession(delay=0, session=Throttled(), backoff=(30,), log=lambda *_: None)
    assert fetcher.get("https://www.canada.ca/en/a.html").status_code == 200
    assert 90 in sleeps


def test_short_timeouts():
    connect, read = ing.TIMEOUT
    assert connect <= 10 and read <= 20


class SlowPagesSession:
    """Times out on the listed URLs the first `times` times each, answers everything else."""

    def __init__(self, pages, slow, times=1):
        self.headers, self.pages, self.slow, self.times, self.calls = {}, pages, dict.fromkeys(slow, 0), times, []

    def get(self, url, timeout):
        self.calls.append(url)
        if url in self.slow and self.slow[url] < self.times:
            self.slow[url] += 1
            raise ing.requests.ReadTimeout("Read timed out")
        return FakeResponse(url, self.pages[url])


def test_page_that_times_out_is_retried_after_the_others(index, splitter, monkeypatch):
    monkeypatch.setattr(ing.time, "sleep", lambda s: None)
    urls = [f"https://www.canada.ca/en/services/benefits/p{i}.html" for i in range(4)]
    pages = {u: html(f"<p>Page {i} about benefits and how to apply for them.</p>") for i, u in enumerate(urls)}
    session = SlowPagesSession(pages, slow=[urls[1]])
    fetcher = ing.PoliteSession(delay=0, session=session, backoff=(30,), log=lambda *_: None)
    stats = ing.ingest(urls, index, fetcher, splitter, embed_batch=2, embed_pause=0, log=lambda *_: None)
    assert session.calls == [urls[0], urls[1], urls[2], urls[3], urls[1]]
    assert stats["deferred_pages"] == 1 and stats["added_pages"] == 4 and stats["failed_pages"] == 0
    assert set(index.stored_pages()) == set(urls)


def test_many_timeouts_in_a_row_go_back_to_backoff(index, splitter, monkeypatch):
    sleeps = []
    monkeypatch.setattr(ing.time, "sleep", sleeps.append)
    n = ing.SKIP_IN_A_ROW
    urls = [f"https://www.canada.ca/en/services/benefits/q{i}.html" for i in range(n + 2)]
    pages = {u: html(f"<p>Page {i} about benefits and how to apply for them.</p>") for i, u in enumerate(urls)}
    # canada.ca stops answering: the first n + 1 pages time out once each.
    session = SlowPagesSession(pages, slow=urls[: n + 1])
    fetcher = ing.PoliteSession(delay=0, session=session, backoff=(30,), log=lambda *_: None)
    stats = ing.ingest(urls, index, fetcher, splitter, embed_batch=2, embed_pause=0, log=lambda *_: None)
    assert stats["deferred_pages"] == n           # n pages put aside without waiting
    assert sleeps.count(30) == 1                  # then one backoff wait instead of skipping on
    assert stats["added_pages"] == n + 2 and stats["failed_pages"] == 0


# ---------------------------------------------------------------- attribution


def test_page_details_reads_title_and_department():
    page = ('<html><head><title>Sign in to your CRA account - Canada.ca</title>'
            '<meta name="dcterms.title" content="Sign in to your CRA account ">'
            '<meta name="dcterms.creator" content="Canada Revenue Agency"></head><main>x</main></html>')
    assert ing.page_details(page) == {"title": "Sign in to your CRA account", "author": "Canada Revenue Agency"}
    assert ing.page_details("<html><title>Dental care - Canada.ca</title></html>") == {"title": "Dental care"}


def test_pages_stored_without_title_are_filled_in_without_reembedding(index, splitter):
    url = "https://www.canada.ca/en/services/benefits/dental.html"
    body = "<p>The Canadian Dental Care Plan helps cover the cost of dental care for eligible residents.</p>"
    old = {url: html(body)}
    ing.ingest([url], index, FakeFetcher(old), splitter, embed_batch=2, embed_pause=0,
               log=lambda *_: None, lastmods={url: "2026-11-01"})
    # Simulate a page stored before titles were recorded.
    data = index.collection.get(include=["metadatas"])
    index.collection.update(ids=data["ids"], metadatas=[{**m, "meta_version": 1} for m in data["metadatas"]])
    embedded = index.collection.count()

    new = {url: '<html><head><meta name="dcterms.title" content="Canadian Dental Care Plan">'
                '<meta name="dcterms.creator" content="Employment and Social Development Canada"></head>'
                f"<main>{body}</main></html>"}
    fetcher = FakeFetcher(new)
    stats = ing.ingest([url], index, fetcher, splitter, embed_batch=2, embed_pause=0,
                       log=lambda *_: None, lastmods={url: "2026-11-01"})
    assert fetcher.calls == [url]                      # fetched once more despite the same lastmod
    assert stats["retagged_pages"] == 1 and stats["chunks_added"] == 0
    assert index.collection.count() == embedded
    meta = index.collection.get(include=["metadatas"])["metadatas"][0]
    assert meta["title"] == "Canadian Dental Care Plan" and meta["author"].startswith("Employment")

    # Now up to date: the next run skips it by lastmod without fetching.
    fetcher = FakeFetcher(new)
    ing.ingest([url], index, fetcher, splitter, embed_batch=2, embed_pause=0,
               log=lambda *_: None, lastmods={url: "2026-11-01"})
    assert fetcher.calls == []
