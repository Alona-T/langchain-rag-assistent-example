"""One place for the embedding model and the Chroma collection it lives in.

Vectors from different embedding models cannot be compared, so each model
gets its own collection, and the collection records which model filled it.
open_vector_store() refuses to search a collection with the wrong model's
vectors instead of returning nonsense matches.

The first index used voyage-3-large in the collection "rag_data". It is left
as it is in chroma_db/ and is no longer read.
"""

from __future__ import annotations

EMBEDDING_MODEL = "voyage-4-large"
COLLECTION = "service_canada_voyage4_large"
PERSIST_DIR = "./chroma_db"

# docs.voyageai.com/docs/pricing, checked 2026-11-27: $0.12 per million tokens
# after the first 200 million tokens, which are free on every account.
PRICE_PER_MILLION_TOKENS = 0.12
FREE_TOKENS = 200_000_000

# Embedding requests. voyage-4-large allows 3,000,000 tokens and 2,000
# requests a minute on a paid account (Voyage dashboard, 2026-11-27), and up
# to 1,000 texts or 120,000 tokens per request. A chunk is about 250 tokens,
# so 128 chunks is about 32,000 tokens per request, and no pause is needed:
# fetching 1 page a second makes about 7 chunks a second, roughly 105,000
# tokens a minute, far below the limit. Without a payment method Voyage allows
# 3 requests and 10,000 tokens a minute: use --embed-batch 5 --embed-pause 21.
EMBED_BATCH = 128
EMBED_PAUSE = 0.0


class EmbeddingModelMismatch(RuntimeError):
    pass


def check_collection_model(collection, model: str = EMBEDDING_MODEL) -> None:
    """Raise if the collection holds vectors from another model (or from an unknown one)."""
    recorded = (collection.metadata or {}).get("embedding_model")
    if recorded == model:
        return
    if recorded is None and collection.count() == 0:
        return
    raise EmbeddingModelMismatch(
        f"Collection {collection.name!r} holds vectors from {recorded or 'an unrecorded model'}, "
        f"but this code embeds with {model}. Use a new collection or rebuild it with ingest_sitemap.py --rebuild."
    )


def open_vector_store(embeddings=None, rebuild: bool = False, collection: str = COLLECTION,
                      persist_directory: str = PERSIST_DIR, model: str = EMBEDDING_MODEL):
    """Chroma store for `model`, created with the model recorded in its metadata."""
    from langchain_community.vectorstores import Chroma

    if embeddings is None:
        from langchain_voyageai import VoyageAIEmbeddings

        embeddings = VoyageAIEmbeddings(model=model)

    def make():
        return Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=persist_directory,
            collection_metadata={"embedding_model": model},
        )

    store = make()
    if rebuild:
        store.delete_collection()
        store = make()
    check_collection_model(store._collection, model)
    return store
