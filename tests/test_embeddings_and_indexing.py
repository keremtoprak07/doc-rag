import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from doc_rag.chunking import RecursiveCharacterChunker, SectionAwareChunker
from doc_rag.embeddings import BaseEmbedder, HashEmbedder, SentenceTransformerEmbedder
from doc_rag.indexing import (
    BM25Index,
    ChromaVectorStore,
    DocumentIndexer,
    tokenize_text,
)
from doc_rag.schemas import Chunk, ChunkMetadata, DocumentPage


def make_chunk(
    chunk_id: str,
    text: str,
    page: int | None = None,
    section: str | None = None,
    chunk_index: int = 0,
    source: str = "doc.md",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source=source,
            page=page,
            section=section,
            start_char=0,
            end_char=len(text),
            chunk_index=chunk_index,
        ),
    )


CHUNKS = [
    make_chunk("a", "İstanbul şehrinde yağmur var.", chunk_index=0),
    make_chunk("b", "Kurulum adımları", page=2, section="Giriş > Kurulum", chunk_index=1),
    make_chunk("c", "Boş başlık altı", page=3, section="", chunk_index=2),
]


def upsert_vectors(store: ChromaVectorStore, chunks: list[Chunk]) -> None:
    store.upsert(chunks, HashEmbedder().embed_texts([c.text for c in chunks]))


# --- tokenizer ---


def test_tokenize_text_keeps_turkish_characters() -> None:
    assert tokenize_text("İSTANBUL'da, çığ; öğüt (şüphe)!") == [
        "istanbul",
        "da",
        "çığ",
        "öğüt",
        "şüphe",
    ]


def test_tokenize_text_handles_decomposed_unicode() -> None:
    assert tokenize_text("İzmir çay") == ["izmir", "çay"]


# --- HashEmbedder ---


@pytest.mark.parametrize("dimension", [1, 16, 128])
def test_hash_embedder_dimension_and_norm(dimension: int) -> None:
    embedder = HashEmbedder(dimension)

    vectors = embedder.embed_texts(["Türkçe metin", "bir bir iki", "", "?!"])

    assert embedder.dimension == dimension
    assert len(vectors) == 4
    for vector in vectors:
        assert len(vector) == dimension
        assert math.isclose(math.hypot(*vector), 1.0)


def test_hash_embedder_is_deterministic_and_case_insensitive() -> None:
    first, second = HashEmbedder(), HashEmbedder()

    assert first.embed_query("İzmir güzel") == second.embed_query("izmir GÜZEL!")
    assert first.embed_query("izmir") == first.embed_texts(["izmir"])[0]
    assert first.embed_query("izmir") != first.embed_query("ankara")


def test_hash_embedder_is_deterministic_across_processes() -> None:
    code = (
        "from doc_rag.embeddings import HashEmbedder;"
        "print(HashEmbedder(8).embed_query('alpha beta gamma'))"
    )

    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout

    assert output.strip() == str(HashEmbedder(8).embed_query("alpha beta gamma"))


def test_embedder_validation() -> None:
    with pytest.raises(ValueError):
        HashEmbedder(0)
    with pytest.raises(TypeError):
        BaseEmbedder()  # type: ignore[abstract]


# --- SentenceTransformerEmbedder (model indirmeden) ---


class FakeVectors:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def tolist(self) -> list[list[float]]:
        return self.rows


class FakeModel:
    instances: list["FakeModel"] = []

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.init_args = (model_name, device)
        self.encode_kwargs: dict = {}
        FakeModel.instances.append(self)

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: list[str], **kwargs: object) -> FakeVectors:
        self.encode_kwargs = kwargs
        return FakeVectors([[1.0, 0.0] for _ in texts])


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> list[FakeModel]:
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(FakeModel, "instances", [])
    return FakeModel.instances


def test_sentence_transformer_is_lazy(fake_models: list[FakeModel]) -> None:
    embedder = SentenceTransformerEmbedder(device="cpu")
    assert embedder.embed_texts([]) == []
    assert fake_models == []

    assert embedder.embed_texts(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert embedder.embed_query("c") == [1.0, 0.0]
    assert embedder.dimension == 2

    [model] = fake_models
    assert model.init_args == ("BAAI/bge-m3", "cpu")
    assert model.encode_kwargs["normalize_embeddings"] is True


def test_sentence_transformer_dimension_triggers_load(
    fake_models: list[FakeModel],
) -> None:
    embedder = SentenceTransformerEmbedder("ozel/model")

    assert embedder.dimension == 2
    assert fake_models[0].init_args == ("ozel/model", None)


def test_real_library_has_the_methods_we_call() -> None:
    from sentence_transformers import SentenceTransformer

    assert callable(SentenceTransformer.get_embedding_dimension)
    assert callable(SentenceTransformer.encode)


# --- ChromaVectorStore ---


def test_vector_store_persists_and_preserves_metadata(tmp_path: Path) -> None:
    upsert_vectors(ChromaVectorStore(tmp_path), CHUNKS)

    reopened = ChromaVectorStore(tmp_path)

    assert reopened.count() == 3
    assert reopened.get_all_chunks() == CHUNKS


def test_vector_store_persists_across_processes(tmp_path: Path) -> None:
    upsert_vectors(ChromaVectorStore(tmp_path), CHUNKS)
    code = (
        "import sys; from doc_rag.indexing import ChromaVectorStore;"
        "print(ChromaVectorStore(sys.argv[1]).count())"
    )

    output = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert output.strip() == "3"


def test_vector_store_uses_cosine(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path)

    assert store._collection.configuration["hnsw"]["space"] == "cosine"


def test_vector_store_upsert_is_idempotent_and_overwrites(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path)
    upsert_vectors(store, [make_chunk("a", "eski", page=4, section="Bölüm")])
    upsert_vectors(store, [make_chunk("a", "yeni")])

    # None değerleri önceki page/section değerlerinin üzerine yazılmalı.
    assert store.get_all_chunks() == [make_chunk("a", "yeni")]


def test_vector_store_validation_and_empty(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path)
    store.upsert([], [])

    assert store.count() == 0
    assert store.get_all_chunks() == []
    with pytest.raises(ValueError):
        store.upsert(CHUNKS, [])


# --- BM25Index ---


def test_bm25_persists_and_preserves_metadata(tmp_path: Path) -> None:
    path = tmp_path / "alt" / "bm25.json"
    BM25Index(path).upsert(CHUNKS)

    reopened = BM25Index(path)

    assert reopened.count() == 3
    assert reopened.chunks == CHUNKS
    assert reopened.bm25 is not None
    scores = reopened.bm25.get_scores(tokenize_text("İSTANBUL"))
    assert scores[0] > scores[1] == scores[2] == 0


def test_bm25_upsert_is_idempotent_and_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "bm25.json"
    index = BM25Index(path)
    index.upsert(CHUNKS)
    index.upsert(CHUNKS)
    index.upsert([make_chunk("a", "güncel metin")])

    for instance in (index, BM25Index(path)):
        assert instance.count() == 3
        assert instance.chunks[0] == make_chunk("a", "güncel metin")


def test_bm25_empty_and_tokenless(tmp_path: Path) -> None:
    index = BM25Index(tmp_path / "bm25.json")
    assert index.count() == 0
    assert index.bm25 is None

    index.upsert([make_chunk("a", "---")])

    assert index.count() == 1
    assert index.bm25 is None


# --- DocumentIndexer ---


def test_indexer_reindexing_same_document(tmp_path: Path) -> None:
    chunker = SectionAwareChunker(60, 10)
    page = DocumentPage(source="doc.md", page=None, content="Önsöz.\n\n# A\n\neski metin")
    chunks = chunker.chunk_pages([page])
    indexer = DocumentIndexer(HashEmbedder(), tmp_path)

    first = indexer.index_chunks(chunks)
    second = indexer.index_chunks(chunks)
    page.content = page.content.replace("eski", "yeni")
    updated = chunker.chunk_pages([page])
    third = indexer.index_chunks(updated)

    assert first == second == third
    assert first.indexed_chunks == first.total_vector_count == len(chunks) == 2
    assert first.total_bm25_count == 2

    reopened = DocumentIndexer(HashEmbedder(), tmp_path)
    assert reopened.vector_store.get_all_chunks() == updated
    assert reopened.bm25_index.chunks == updated


def test_indexer_duplicates_empty_input_and_collections(tmp_path: Path) -> None:
    indexer = DocumentIndexer(HashEmbedder(), tmp_path)
    stats = indexer.index_chunks([make_chunk("a", "eski"), make_chunk("a", "yeni")])

    assert stats.indexed_chunks == stats.total_vector_count == 1
    assert indexer.vector_store.get_all_chunks()[0].text == "yeni"
    assert indexer.index_chunks([]).indexed_chunks == 0

    other = DocumentIndexer(HashEmbedder(), tmp_path, collection_name="diger")
    assert other.vector_store.count() == other.bm25_index.count() == 0


def test_indexer_removes_stale_chunks_when_document_shrinks(tmp_path: Path) -> None:
    chunker = RecursiveCharacterChunker(20, 0)
    paragraphs = [f"paragraf {i} metin" for i in range(5)]

    def chunks_of(source: str, texts: list[str]) -> list[Chunk]:
        page = DocumentPage(source=source, page=None, content="\n\n".join(texts))
        return chunker.chunk_pages([page])

    other = chunks_of("diger.md", ["başka doküman"])
    indexer = DocumentIndexer(HashEmbedder(), tmp_path)
    full = indexer.index_chunks(chunks_of("a.md", paragraphs) + other)
    assert (full.total_vector_count, full.total_bm25_count) == (6, 6)

    assert len(chunks_of("a.md", paragraphs)) == 5
    updated = chunks_of("a.md", ["yeni bir paragraf", "ikinci paragraf"])
    stats = indexer.index_chunks(updated)

    assert len(updated) == 2
    assert stats.indexed_chunks == 2
    assert (stats.total_vector_count, stats.total_bm25_count) == (3, 3)
    for stores in (indexer, DocumentIndexer(HashEmbedder(), tmp_path)):
        for stored in (stores.vector_store.get_all_chunks(), stores.bm25_index.chunks):
            texts = {c.text for c in stored if c.metadata.source == "a.md"}
            assert texts == {"yeni bir paragraf", "ikinci paragraf"}
            assert [c for c in stored if c.metadata.source == "diger.md"] == other


def test_prune_missing_sources_removes_deleted_files(tmp_path: Path) -> None:
    indexer = DocumentIndexer(HashEmbedder(), tmp_path)
    indexer.index_chunks([
        make_chunk("a1", "alfa metin", source="a.md"),
        make_chunk("b1", "beta metin", source="b.md"),
        make_chunk("c1", "gama metin", source="c.md"),
    ])

    removed = indexer.prune_missing_sources({"a.md"})

    assert removed == ["b.md", "c.md"]
    for stores in (indexer, DocumentIndexer(HashEmbedder(), tmp_path)):
        assert stores.vector_store.sources() == stores.bm25_index.sources() == {"a.md"}
        assert (stores.vector_store.count(), stores.bm25_index.count()) == (1, 1)
    assert indexer.prune_missing_sources({"a.md"}) == []


def test_delete_by_source_on_stores(tmp_path: Path) -> None:
    chunks = [
        make_chunk("a", "bir", source="x.md"),
        make_chunk("b", "iki", source="y.md"),
    ]
    store = ChromaVectorStore(tmp_path)
    upsert_vectors(store, chunks)
    bm25 = BM25Index(tmp_path / "bm25.json")
    bm25.upsert(chunks)

    store.delete_by_source("x.md")
    store.delete_by_source("yok.md")
    bm25.delete_by_source("x.md")
    bm25.delete_by_source("yok.md")

    assert store.get_all_chunks() == chunks[1:]
    assert bm25.chunks == chunks[1:] == BM25Index(tmp_path / "bm25.json").chunks
    bm25.delete_by_source("y.md")
    assert bm25.count() == 0 and bm25.bm25 is None
