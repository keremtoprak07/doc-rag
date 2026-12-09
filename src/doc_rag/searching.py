"""Dense, BM25 ve RRF ile birleştirilmiş hybrid arama."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from doc_rag.embeddings import BaseEmbedder
from doc_rag.indexing import BM25Index, ChromaVectorStore, check_top_k
from doc_rag.schemas import Chunk, SearchResult


class BaseRetriever(ABC):
    @abstractmethod
    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        """En alakalı `top_k` sonucu azalan skorla döndürür.

        `source_filter` verilirse yalnızca o kaynak dosyadan sonuç gelir.
        Boş sorgu veya boş indekste `[]` döner.
        """


def _to_results(
    pairs: Sequence[tuple[Chunk, float]], retriever: str
) -> list[SearchResult]:
    return [
        SearchResult(chunk=chunk, score=score, rank=rank, retriever=retriever)  # type: ignore[arg-type]
        for rank, (chunk, score) in enumerate(pairs, start=1)
    ]


class DenseRetriever(BaseRetriever):
    """Vektör benzerliği (cosine) ile arama."""

    def __init__(self, vector_store: ChromaVectorStore, embedder: BaseEmbedder) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        check_top_k(top_k)
        if not query.strip():
            return []
        embedding = self.embedder.embed_query(query)
        pairs = self.vector_store.query(embedding, top_k, source_filter)
        return _to_results(pairs, "dense")


class BM25Retriever(BaseRetriever):
    """Kelime eşleşmesine dayalı BM25 araması."""

    def __init__(self, bm25_index: BM25Index) -> None:
        self.bm25_index = bm25_index

    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        check_top_k(top_k)
        return _to_results(self.bm25_index.query(query, top_k, source_filter), "bm25")


class HybridRetriever(BaseRetriever):
    """Dense ve BM25 sıralamalarını Reciprocal Rank Fusion ile birleştirir.

    rrf_score = dense_weight / (rrf_k + dense_rank) + bm25_weight / (rrf_k + bm25_rank)
    Chunk bir listede yoksa ilgili terim 0'dır. Eşit skorlarda dense'ten gelen
    önce sıralanır.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        candidate_multiplier: int = 3,
    ) -> None:
        if rrf_k < 0:
            raise ValueError(f"rrf_k negatif olamaz: {rrf_k}")
        if dense_weight < 0 or bm25_weight < 0:
            raise ValueError("Ağırlıklar negatif olamaz")
        if candidate_multiplier < 1:
            raise ValueError(f"candidate_multiplier en az 1 olmalı: {candidate_multiplier}")
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.candidate_multiplier = candidate_multiplier

    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        check_top_k(top_k)
        candidates = top_k * self.candidate_multiplier
        dense = self.dense_retriever.search(query, candidates, source_filter)
        bm25 = self.bm25_retriever.search(query, candidates, source_filter)

        chunks: dict[str, Chunk] = {}
        scores: dict[str, float] = {}
        components: dict[str, dict[str, float]] = {}
        for name, weight, results in (
            ("dense", self.dense_weight, dense),
            ("bm25", self.bm25_weight, bm25),
        ):
            for result in results:
                chunk_id = result.chunk.chunk_id
                chunks.setdefault(chunk_id, result.chunk)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (
                    self.rrf_k + result.rank
                )
                components.setdefault(chunk_id, {}).update(
                    {f"{name}_rank": float(result.rank), f"{name}_score": result.score}
                )

        ranked = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
        return [
            SearchResult(
                chunk=chunks[chunk_id],
                score=scores[chunk_id],
                rank=rank,
                retriever="hybrid",
                component_scores=components[chunk_id],
            )
            for rank, chunk_id in enumerate(ranked[:top_k], start=1)
        ]
