from pathlib import Path

import pytest

from doc_rag.embeddings import HashEmbedder
from doc_rag.indexing import BM25Index, ChromaVectorStore, DocumentIndexer
from doc_rag.schemas import Chunk, ChunkMetadata, SearchResult
from doc_rag.searching import (
    BM25Retriever,
    BaseRetriever,
    DenseRetriever,
    HybridRetriever,
)


def make_chunk(chunk_id: str, text: str, source: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source=source, start_char=0, end_char=len(text), chunk_index=0
        ),
    )


CHUNKS = [
    make_chunk("kedi", "kedi evde uyuyor", "hayvanlar.md"),
    make_chunk("kopek", "köpek bahçede koşuyor", "hayvanlar.md"),
    make_chunk("elma-agac", "kırmızı elma ağaçta olgunlaştı", "meyve.md"),
    make_chunk("muz", "muz sarı bir meyvedir", "meyve.md"),
    make_chunk("python", "python bir programlama dilidir", "teknoloji.md"),
    make_chunk("elma-tel", "elma yeni bir telefon çıkardı", "teknoloji.md"),
]


class Retrievers:
    def __init__(self, path: Path, chunks: list[Chunk]) -> None:
        embedder = HashEmbedder(512)
        self.indexer = DocumentIndexer(embedder, path)
        self.indexer.index_chunks(chunks)
        self.dense = DenseRetriever(self.indexer.vector_store, embedder)
        self.bm25 = BM25Retriever(self.indexer.bm25_index)
        self.hybrid = HybridRetriever(self.dense, self.bm25)

    @property
    def all(self) -> list[BaseRetriever]:
        return [self.dense, self.bm25, self.hybrid]


@pytest.fixture
def populated(tmp_path: Path) -> Retrievers:
    return Retrievers(tmp_path, CHUNKS)


@pytest.fixture
def empty(tmp_path: Path) -> Retrievers:
    return Retrievers(tmp_path, [])


def ids(results: list[SearchResult]) -> list[str]:
    return [result.chunk.chunk_id for result in results]


def assert_ranked(results: list[SearchResult], retriever: str) -> None:
    assert [result.rank for result in results] == list(range(1, len(results) + 1))
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert {result.retriever for result in results} <= {retriever}


# --- DenseRetriever ---


def test_dense_search(populated: Retrievers) -> None:
    results = populated.dense.search("kedi evde uyuyor", top_k=3)

    assert len(results) == 3
    assert_ranked(results, "dense")
    assert results[0].chunk == CHUNKS[0]
    assert results[0].score == pytest.approx(1.0)  # Aynı metin: cosine = 1


def test_dense_top_k_larger_than_index(populated: Retrievers) -> None:
    assert len(populated.dense.search("elma", top_k=100)) == len(CHUNKS)


# --- BM25Retriever ---


def test_bm25_search_returns_only_matching_chunks(populated: Retrievers) -> None:
    results = populated.bm25.search("Kırmızı ELMA", top_k=5)

    assert ids(results) == ["elma-agac", "elma-tel"]
    assert_ranked(results, "bm25")
    assert populated.bm25.search("kırmızı elma", top_k=1)[0].chunk == CHUNKS[2]


def test_bm25_matches_turkish_characters(populated: Retrievers) -> None:
    assert ids(populated.bm25.search("KÖPEK koşuyor")) == ["kopek"]
    assert ids(populated.bm25.search("İnek")) == []


# --- HybridRetriever ---


def test_hybrid_chunk_in_both_lists_beats_single_list_chunk(
    populated: Retrievers,
) -> None:
    results = populated.hybrid.search("kırmızı elma", top_k=6)

    assert_ranked(results, "hybrid")
    assert ids(results)[:2] == ["elma-agac", "elma-tel"]

    both = results[0].component_scores
    assert both.keys() == {"dense_rank", "dense_score", "bm25_rank", "bm25_score"}
    assert both["dense_rank"] == both["bm25_rank"] == 1.0
    assert results[0].score == pytest.approx(2 / 61)

    dense_only = next(r for r in results if r.chunk.chunk_id == "muz")
    assert dense_only.component_scores.keys() == {"dense_rank", "dense_score"}
    assert dense_only.score < results[0].score
    assert dense_only.score == pytest.approx(1 / (60 + dense_only.component_scores["dense_rank"]))


def test_hybrid_deduplicates_and_respects_top_k(populated: Retrievers) -> None:
    results = populated.hybrid.search("elma", top_k=4)

    assert len(results) == 4
    assert len(set(ids(results))) == 4


# --- RRF matematiği (sabit sıralamalarla) ---


class StubRetriever(DenseRetriever, BM25Retriever):
    """Sabit sıralama döndürür ve çağrı argümanlarını kaydeder."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.calls: list[tuple[str, int, str | None]] = []

    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        self.calls.append((query, top_k, source_filter))
        return [
            SearchResult(
                chunk=make_chunk(chunk_id, chunk_id, "s.md"),
                score=1.0 / rank,
                rank=rank,
                retriever="dense",
            )
            for rank, chunk_id in enumerate(self.ranking, start=1)
        ]


def test_rrf_formula_weights_and_candidates() -> None:
    dense, bm25 = StubRetriever(["A", "B", "C"]), StubRetriever(["B", "D", "A"])
    hybrid = HybridRetriever(
        dense, bm25, rrf_k=10, dense_weight=2.0, bm25_weight=0.5, candidate_multiplier=4
    )

    results = hybrid.search("sorgu", top_k=3, source_filter="s.md")

    expected = {
        "A": 2.0 / 11 + 0.5 / 13,
        "B": 2.0 / 12 + 0.5 / 11,
        "C": 2.0 / 13,
        "D": 0.5 / 12,
    }
    assert ids(results) == ["A", "B", "C"]
    for result in results:
        assert result.score == pytest.approx(expected[result.chunk.chunk_id])
    assert results[0].component_scores == {
        "dense_rank": 1.0,
        "dense_score": 1.0,
        "bm25_rank": 3.0,
        "bm25_score": pytest.approx(1 / 3),
    }
    assert results[2].component_scores.keys() == {"dense_rank", "dense_score"}
    assert dense.calls == bm25.calls == [("sorgu", 12, "s.md")]


def test_rrf_ties_prefer_dense_and_zero_weight_disables_retriever() -> None:
    tied = HybridRetriever(StubRetriever(["A"]), StubRetriever(["B"]))
    assert ids(tied.search("q")) == ["A", "B"]

    dense_off = HybridRetriever(
        StubRetriever(["A"]), StubRetriever(["B"]), dense_weight=0.0
    )
    assert ids(dense_off.search("q")) == ["B", "A"]


# --- source_filter ---


@pytest.mark.parametrize("source", ["meyve.md", "teknoloji.md", "hayvanlar.md"])
def test_source_filter_restricts_all_retrievers(
    populated: Retrievers, source: str
) -> None:
    for retriever in populated.all:
        results = retriever.search("elma kedi python", top_k=10, source_filter=source)

        assert results, type(retriever).__name__
        assert {r.chunk.metadata.source for r in results} == {source}


def test_source_filter_without_matches(populated: Retrievers) -> None:
    for retriever in populated.all:
        assert retriever.search("elma", source_filter="yok.md") == []


# --- Boş indeks / boş sorgu / geçersiz top_k ---


def test_empty_index_returns_empty_list(empty: Retrievers) -> None:
    for retriever in empty.all:
        assert retriever.search("elma") == []
        assert retriever.search("elma", source_filter="a.md") == []


@pytest.mark.parametrize("query", ["", "   \n", "?!"])
def test_empty_query_returns_empty_list(populated: Retrievers, query: str) -> None:
    assert populated.bm25.search(query) == []
    if query.strip() == "":
        assert populated.dense.search(query) == []
        assert populated.hybrid.search(query) == []


def test_tokenless_query_has_no_bm25_or_hybrid_bm25_part(
    populated: Retrievers,
) -> None:
    results = populated.hybrid.search("?!", top_k=2)

    assert all("bm25_rank" not in r.component_scores for r in results)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(populated: Retrievers, top_k: int) -> None:
    for retriever in populated.all:
        with pytest.raises(ValueError):
            retriever.search("elma", top_k=top_k)
    with pytest.raises(ValueError):
        populated.indexer.vector_store.query([0.0] * 512, top_k=0)
    with pytest.raises(ValueError):
        populated.indexer.bm25_index.query("elma", top_k=0)


def test_hybrid_parameter_validation(populated: Retrievers) -> None:
    for kwargs in ({"rrf_k": -1}, {"dense_weight": -1.0}, {"candidate_multiplier": 0}):
        with pytest.raises(ValueError):
            HybridRetriever(populated.dense, populated.bm25, **kwargs)


def test_store_query_on_empty_index(tmp_path: Path) -> None:
    assert ChromaVectorStore(tmp_path).query([1.0, 0.0]) == []
    assert BM25Index(tmp_path / "b.json").query("elma") == []
