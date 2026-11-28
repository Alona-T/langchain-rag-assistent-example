# Service Canada Assistant

> **Unofficial demo.** This is an independent portfolio project. It is not affiliated with or endorsed by Service Canada or the Government of Canada. Answers can be wrong or out of date; always check the linked page on [canada.ca](https://www.canada.ca/en.html). See [Content and terms of use](#content-and-terms-of-use).

A small retrieval-augmented generation (RAG) example. It crawls a sample of English pages on [canada.ca](https://www.canada.ca/en.html), stores them in a local vector database, and answers questions in a chat page using only that stored text.

The chat is a Service Canada assistant. If the indexed pages do not contain the answer, it says it does not know.

## How it works

1. **Crawl.** `rag_data.py` starts at `https://www.canada.ca/en.html` and follows links inside each page’s `<main>` content. It stays on `www.canada.ca`, keeps only English paths (`/en/`), and skips search pages and PDFs. It stops at 50 pages and waits one second between requests.
2. **Split.** Each page’s main text is cut into chunks of about 1,000 characters, with 200 characters of overlap, so a question can match a short passage instead of a whole page.
3. **Embed and store.** Chunks are embedded with Voyage AI (`voyage-4-large`) and saved in a local Chroma database at `chroma_db/`, in the collection `service_canada_voyage4_large`. Both are set in [`settings.py`](settings.py). The collection records which model filled it, and the app refuses to search a collection made by a different model, because vectors from two models cannot be compared. The first index (`voyage-3-large`, collection `rag_data`) stays in `chroma_db/` but is no longer read.
4. **Answer.** When you ask a question, `query_rag.py` embeds it and keeps the three closest chunks that are not copies of each other and are close enough to the question. It sends those chunks to Claude (`claude-sonnet-5-5`), which is instructed to use only that text. If nothing is close enough, the answer is “I do not know.”

```
canada.ca pages → chunks → Voyage embeddings → Chroma
                                                      ↓
you type a question → nearest chunks → Claude → answer in the chat
```

## Chat

`app.py` serves the page and a single API:

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/` | Chat page (`static/index.html`) |
| POST | `/ask` | Body `{"question": "..."}`. Returns `{"answer": "...", "contexts": ["..."], "sources": ["..."], "source_status": ["..."], "source_titles": ["..."], "source_authors": ["..."], "disclaimer": "..."}`. Every answer carries a fixed "not legal, tax, immigration or financial advice" note, added by code rather than by the model so it cannot be left out. The page shows the answer and, for each source, the page title linked to the original on canada.ca and the department that published it. A previous version is badged. Questions must be 1–2000 characters. |

The page is only bound to your machine, at [http://127.0.0.1:8765](http://127.0.0.1:8765). Suggested questions on the welcome screen are sent the same way as anything you type.

You can also ask from the terminal, without the page:

```bash
python query_rag.py
```

That runs one sample question: “Does Canada offer EI benefits?”

## Setup

Python 3.12 and two API keys are required:

- `VOYAGE_API_KEY` from [Voyage AI](https://www.voyageai.com/) — embeddings while indexing and while answering
- `ANTHROPIC_API_KEY` from [Anthropic](https://console.anthropic.com/) — the chat model

`.env.example` lists the variable names with no values. Copy it and fill in your keys:

```bash
cp .env.example .env
```

Install the libraries and create the index. Indexing crawls the site, so it takes a few minutes.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -U langchain-community langchain-text-splitters "langchain-voyageai>=0.4.1" langchain-anthropic chromadb beautifulsoup4 requests python-dotenv
python rag_data.py
```

`chroma_db/` is created beside the scripts. Run `rag_data.py` again only when you want to rebuild the index. A new run replaces the collection, drops tracking parameters such as `utm_` from page URLs, and skips duplicate chunks.

## Index from the sitemap

`ingest_sitemap.py` builds the index from canada.ca's own page list instead of walking links from the homepage. What it indexes is set in [`scope.toml`](scope.toml): English pages from 24 whole canada.ca sections, including Employment and Social Development, Immigration, Revenue Agency, Health Canada, Public Health and the services hub. That comes to about 93,965 pages, as of November 2026. Edit the `sections` list to add or drop a section (each line shows its page count), or uncomment `"/news/"` under `exclude` to drop news releases.

**All the pages.** canada.ca lists about 274,000 English pages in [its sitemap index](https://www.canada.ca/sitemap.xml), across 146 sections. To see every one of them, with its section, last-modified date, and whether robots.txt allows it and `scope.toml` includes it, run this. It fetches only the sitemaps, about 150 requests, takes about 3 minutes, and costs nothing:

```bash
python ingest_sitemap.py --inventory pages.csv
```

| Scope | Pages | Page fetching at 1 per second | Voyage embedding (`voyage-4-large`: first 200M tokens free, then $0.12 per million) |
| --- | --- | --- | --- |
| `scope.toml`, 24 sections with news | about 93,965 | about 26 hours | about 164M tokens, free |
| `scope.toml` as set, without news releases | about 55,399 | about 15 hours | about 97M tokens, free |
| Every English page | about 273,875 | about 76 hours | about 480M tokens, about $34 |

These estimates assume about 7 chunks of 250 tokens per page, which is what the first index averaged. Six of the sections (housing, innovation, natural resources, Parks Canada, Transport Canada, fisheries) list only news releases in their www.canada.ca sitemap, because those departments publish their main content on their own sites.

**Long runs resume.** Each chunk stores its page's sitemap `lastmod`. If a run stops, running it again skips every page whose `lastmod` has not changed, without fetching it, so it picks up where it left off.

**Slow pages do not hold up the run.** A page that does not answer within 20 seconds is put aside and retried, with waits of 30 seconds up to 15 minutes, after every other page is done. If 5 pages in a row get no answer, canada.ca is probably throttling the whole run, so the script waits before the next page instead of skipping on.

- **robots.txt.** Every page is checked against [canada.ca/robots.txt](https://www.canada.ca/robots.txt), including its wildcard rules such as `/en/*/search.html`, which Python 3.12's `urllib.robotparser` does not understand. `/en/service-canada/` and `/fr/service-canada/` are disallowed there, so those pages are never fetched.
- **Polite fetching.** One request at a time, one second apart (`--delay`), or longer if robots.txt sets a `Crawl-delay`.
- **One copy of each page.** URLs lose their query string, so `?utm_source=...` links do not create a second copy.
- **Safe to run again.** Chunks get stable IDs from their page URL. A page whose text has not changed is skipped, a changed page has its old chunks replaced, and a chunk whose text is already stored, such as a repeated notice, is stored once. Old chunks from `rag_data.py` are replaced page by page, or all at once with `--rebuild`.
- **Language.** English only for now (`languages = ["en"]` in `scope.toml`). Each chunk records `language`, and `voyage-4-large` embeds French too, so adding `"fr"` and the French sitemaps later needs no code change.

```bash
python ingest_sitemap.py --dry-run            # list the pages in scope, with this estimate
python ingest_sitemap.py --max-pages 50       # a quick first index
python ingest_sitemap.py                      # everything in scope.toml
python ingest_sitemap.py --prefix /en/services/taxes/   # one-off scope, ignores scope.toml prefixes
```

### Current pages first, older versions kept

Some canada.ca pages have an older copy, such as the [Dental Benefits Guide](https://www.canada.ca/en/services/benefits/dental/dental-care-plan/guide.html) (effective April 1, 2026) and its [previous version](https://www.canada.ca/en/services/benefits/dental/dental-care-plan/guide/previous-version.html) (effective December 7, 2025). Both stay in the index, and `freshness.py` tags every chunk with `status` (`current`, `previous_version` or `archived`), `effective_date`, `date_modified` and, for a previous version, `superseded_by`.

- **At question time**, `query_rag.py` ranks current chunks first. An older chunk counts as 0.15 farther away and at most one goes to the model. Each passage carries a label such as `[PREVIOUS VERSION, no longer in effect; effective December 7, 2025]`, and the prompt tells Claude to answer from current information and name the previous version when it mentions it. `/ask` also returns `source_status`.
- **Already indexed?** Run `python ingest_sitemap.py --retag`. It tags the stored chunks from their URL and text without fetching or embedding anything. A normal re-run also tags unchanged pages without re-embedding them.
- **Eval cases** are in `evals/freshness_cases.csv`: the current guide must win, the older one is used only when asked about, and always labelled.

Embedding sends 128 chunks per request with no pause (`--embed-batch`, `--embed-pause`, defaults in `settings.py`). That is about 32,000 tokens a request, well inside `voyage-4-large`'s paid-tier limits of 3M tokens and 2,000 requests a minute, so fetching pages at 1 per second stays the slow step. A Voyage account with no payment method is limited to 3 requests and 10,000 tokens a minute: use `--embed-batch 5 --embed-pause 21`. The free 200M tokens apply either way. To switch models later, change `EMBEDDING_MODEL` and `COLLECTION` in `settings.py` together, and index again.

The tests run offline, with no network and no API keys:

```bash
pip install pytest
python -m pytest tests -q
```

## Index report

The index (`chroma_db/`, several GB) is not committed: it is too large for GitHub and anyone can rebuild it with `ingest_sitemap.py`. [`INDEX_REPORT.md`](INDEX_REPORT.md) is the committed record of what it holds: pages and chunks per topic and department, freshness, estimated tokens, and how the indexing runs went (retries, time spent). Regenerate it after a run, offline and free:

```bash
python index_report.py
```

## Run the chat

```bash
source venv/bin/activate
python app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765), type a question, and press Ask. Answers come from the pages already in `chroma_db/`. The assistant does not look up canada.ca at question time.

## Project files

| File | Role |
| --- | --- |
| `rag_data.py` | Crawl canada.ca, chunk the pages, embed them, and write Chroma |
| `ingest_sitemap.py` | Index pages from the canada.ca sitemaps, safe to re-run; `--inventory` lists every page |
| `scope.toml` | Which languages, sitemaps and sections get indexed |
| `settings.py` | Embedding model and the Chroma collection it fills |
| `freshness.py` | Tags current, previous-version and archived pages; ranks current ones first |
| `evals/freshness_cases.csv` | Eval cases for up-to-date answers |
| `index_report.py` | Writes `INDEX_REPORT.md` from the local index and the ingest logs |
| `INDEX_REPORT.md` | What the local index holds, and how it was built |
| `tests/` | Offline tests for `ingest_sitemap.py`, `freshness.py` and `index_report.py` |
| `query_rag.py` | Retrieve three chunks and ask Claude for an answer |
| `app.py` | Local web server for the chat |
| `static/index.html` | Chat page |
| `chroma_db/` | Stored embeddings (gitignored; rebuild with `ingest_sitemap.py`) |
| `.env.example` | Variable names only, safe to commit |
| `.env` | Your API keys (gitignored) |

## Content and terms of use

The indexed text, and the copy of it in `chroma_db/`, comes from [canada.ca](https://www.canada.ca/en.html), © His Majesty the King in right of Canada. canada.ca's [terms and conditions](https://www.canada.ca/en/transparency/terms.html) allow reproduction for non-commercial purposes without charge or permission, provided the copy:

- is reproduced with due care for accuracy. The assistant prefers current pages over previous versions, labels older ones, and keeps each page's last-modified date;
- names the complete title and the author. Each chunk stores the page's `dcterms.title` and `dcterms.creator` (the department), and the chat shows both next to each source;
- says that it is a copy of the version at the original URL. Each source links to its canada.ca page, and the chat says the answer is based on copies of those pages.

Also:

- **Non-commercial only.** Commercial use of the content needs written permission from the department responsible for it.
- **Third-party material.** Some canada.ca pages contain material whose copyright is not held by the Government of Canada; it is not covered by the terms above. The index stores text only, no images.
- **No official symbols.** The Canada wordmark, the Arms of Canada and the flag symbol may not be reproduced without authorization, so the app does not use them.
- **Polite crawling.** `ingest_sitemap.py` follows canada.ca's `robots.txt`, sends one request at a time with a delay between requests, and backs off when the site is slow. Set `USER_AGENT` to identify your copy, for example `service-canada-assistent-example/1.0 (+<your repository URL>)`.

This project's own code is separate from the canada.ca content. This section describes how the project follows canada.ca's terms; it is not legal advice.

## Limits

The index is a sample, not the full Service Canada site: at most 50 English HTML pages reached by walking links from the canada.ca homepage. French pages, PDFs, and anything the crawl never reaches are absent, so the assistant will say it does not know. Answers can also be wrong if the retrieved chunks are related but do not actually contain the fact you asked for.

## Relevant Questions
<img width="1798" height="1706" alt="image" src="https://github.com/user-attachments/assets/6fcf006a-db76-4f85-8ed6-b0aa8596f91d" />

## Not relevant question
<img width="1738" height="888" alt="image" src="https://github.com/user-attachments/assets/b2faaee8-cdac-434f-a874-8afe8b7a9de2" />
