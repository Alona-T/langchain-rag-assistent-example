from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()
load_dotenv(".env.example")
from langchain_core.prompts import ChatPromptTemplate
from langchain_voyageai import VoyageAIEmbeddings

import freshness
import settings

# The same model must embed the pages and the questions; open_vector_store()
# refuses a collection that another model filled.
embeddings = VoyageAIEmbeddings(model=settings.EMBEDDING_MODEL)
vector_store = settings.open_vector_store(embeddings)

# Chroma returns a distance: 0 is identical, and larger is less related.
# In-scope pages in the voyage-3-large index landed under 1.0 and unrelated
# questions above it. Re-check this cutoff with the evals for voyage-4-large.
MAX_DISTANCE = 1.0

# Added to every answer by code, not by the model, so it is always there.
DISCLAIMER = (
    "This is general information, not legal, tax, immigration or financial advice. "
    "Check the official page on canada.ca or contact the department before you act."
)
TOP_K = 3

prompt = ChatPromptTemplate.from_template(
    """You are a warm Service Canada Assistant helping someone who wants a quick answer.
Speak directly to them. Open with a friendly sentence, then give the useful details.
Use only the information below. Never mention the context, the source text, or that information was retrieved.
Each passage starts with a label in square brackets saying whether it comes from a CURRENT page or an older one.
Answer with the CURRENT information. A PREVIOUS VERSION or ARCHIVED passage is no longer in effect: use it only when the person asks about earlier rules or when the change matters to them, and then say plainly that it is the previous version and when it applied.
If only older information answers the question, give it, say it may be out of date, and suggest checking canada.ca.
If the information below does not contain the answer, say "I do not know" and offer to help with another question.
Question: {question}
Information: {context}
Answer:
"""
)

llm = ChatAnthropic(model="claude-sonnet-5-5")


def _message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts).strip()


def _status(doc) -> str:
    status = doc.metadata.get("status")
    if status:
        return status
    return freshness.classify(str(doc.metadata.get("source", "")))["status"]


def _canonical_source(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))


def _select_hits(hits, k: int = TOP_K):
    # Close enough, no copies, and current pages ahead of previous versions.
    return freshness.rank_current_first(hits, k, MAX_DISTANCE)


def retrieve(question: str, k: int = TOP_K):
    hits = vector_store.similarity_search_with_score(question, k=k * 8)
    return _select_hits(hits, k)


def answer_question(question: str) -> dict:
    docs = retrieve(question)
    contexts = [doc.page_content for doc in docs]
    sources = [_canonical_source(str(doc.metadata.get("source", ""))) for doc in docs]
    statuses = [_status(doc) for doc in docs]
    # canada.ca's terms ask a copy to name the page's title and author (department).
    titles = [str(doc.metadata.get("title", "")) for doc in docs]
    authors = [str(doc.metadata.get("author", "")) for doc in docs]
    if not contexts:
        return {
            "answer": "I do not know. I can help with another question.",
            "contexts": [],
            "sources": [],
            "source_status": [],
            "source_titles": [],
            "source_authors": [],
            "disclaimer": DISCLAIMER,
        }
    docs_content = "\n\n".join(f"{freshness.label(doc.metadata)}\n{doc.page_content}" for doc in docs)
    message = prompt.invoke({"question": question, "context": docs_content})
    answer = llm.invoke(message)
    return {
        "answer": _message_text(answer) or "I do not know",
        "contexts": contexts,
        "sources": sources,
        "source_status": statuses,
        "source_titles": titles,
        "source_authors": authors,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    result = answer_question("Does Canada offer EI benefits?")
    print(result["answer"])
    print(result["disclaimer"])
    for source in result["sources"]:
        print(source)
