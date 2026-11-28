"""The embedding model guard: never search vectors from one model with another's."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import settings  # noqa: E402


@pytest.fixture
def fake():
    from langchain_core.embeddings import DeterministicFakeEmbedding

    return DeterministicFakeEmbedding(size=8)


def test_uses_voyage_4_large_in_its_own_collection():
    assert settings.EMBEDDING_MODEL == "voyage-4-large"
    assert settings.COLLECTION != "rag_data"


def test_new_collection_records_its_model(tmp_path, fake):
    store = settings.open_vector_store(fake, persist_directory=str(tmp_path))
    store.add_texts(["EI sickness benefits"], ids=["a"])
    reopened = settings.open_vector_store(fake, persist_directory=str(tmp_path))
    assert reopened._collection.metadata["embedding_model"] == "voyage-4-large"
    assert reopened._collection.count() == 1


def test_refuses_collection_from_another_model(tmp_path, fake):
    old = settings.open_vector_store(fake, persist_directory=str(tmp_path), model="voyage-3-large", collection="rag_data")
    old.add_texts(["old"], ids=["a"])
    with pytest.raises(settings.EmbeddingModelMismatch, match="voyage-3-large"):
        settings.open_vector_store(fake, persist_directory=str(tmp_path), collection="rag_data")


def test_refuses_filled_collection_with_no_recorded_model(tmp_path, fake):
    from langchain_community.vectorstores import Chroma

    legacy = Chroma(collection_name="rag_data", embedding_function=fake, persist_directory=str(tmp_path))
    legacy.add_texts(["from the old crawler"], ids=["a"])
    with pytest.raises(settings.EmbeddingModelMismatch, match="unrecorded"):
        settings.open_vector_store(fake, persist_directory=str(tmp_path), collection="rag_data")


def test_rebuild_resets_a_mismatched_collection(tmp_path, fake):
    old = settings.open_vector_store(fake, persist_directory=str(tmp_path), model="voyage-3-large", collection="x_rag")
    old.add_texts(["old"], ids=["a"])
    store = settings.open_vector_store(fake, rebuild=True, persist_directory=str(tmp_path), collection="x_rag")
    assert store._collection.count() == 0
    assert store._collection.metadata["embedding_model"] == "voyage-4-large"


def test_embedding_batch_fits_voyage_limits():
    tokens_per_request = settings.EMBED_BATCH * 250
    assert settings.EMBED_BATCH <= 1000 and tokens_per_request <= 120_000
    assert settings.EMBED_PAUSE == 0
