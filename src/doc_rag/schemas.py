"""Boru hattı aşamaları arasında paylaşılan veri modelleri."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    """Bir dokümanın tek sayfası (MD/TXT için dosyanın tamamı)."""

    source: str
    page: int | None  # PDF için 1-tabanlı, MD/TXT için None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Chunk'ın kaynağı ve sayfa metni içindeki konumu."""

    source: str
    page: int | None = None
    section: str | None = None
    start_char: int
    end_char: int
    chunk_index: int


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class IndexStats(BaseModel):
    """Bir indeksleme çağrısının sonucu."""

    indexed_chunks: int  # Bu çağrıda yazılan tekil chunk sayısı
    total_vector_count: int
    total_bm25_count: int


class SearchResult(BaseModel):
    """Bir aramadan dönen sıralı sonuç; yüksek `score` daha alakalı demektir."""

    chunk: Chunk
    score: float  # dense: cosine benzerliği, bm25: BM25 skoru, hybrid: RRF skoru
    rank: int  # 1-tabanlı
    retriever: Literal["dense", "bm25", "hybrid"]
    component_scores: dict[str, float] = Field(default_factory=dict)


class Citation(BaseModel):
    """Yanıttaki `[index]` atfının işaret ettiği kaynak."""

    index: int  # 1-tabanlı; `retrieved_chunks[index - 1]` ile eşleşir
    chunk_id: str
    source: str
    page: int | None = None
    section: str | None = None


class CitationVerification(BaseModel):
    is_valid: bool
    used_indices: list[int]  # Yanıtta geçen geçerli numaralar (ilk görünüm sırasıyla)
    invalid_indices: list[int]  # Kaynak aralığı dışındaki numaralar
    uncited_sentences: list[str]  # Hiç [n] atfı taşımayan cümleler
    has_sufficient_evidence: bool


class GeneratedAnswer(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    verification: CitationVerification
    retrieved_chunks: list[SearchResult]


class EvalExample(BaseModel):
    """Altın veri setindeki bir soru ve beklenen kaynakları."""

    question_id: str
    question: str
    expected_sources: list[str]
    expected_pages: list[int] | None = None
    reference_answer: str | None = None


class RetrievalEvalMetrics(BaseModel):
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float


class QuestionEvalResult(BaseModel):
    question_id: str
    question: str
    retrieval: RetrievalEvalMetrics
    citation_valid: bool | None = None
    citation_precision: float | None = None
    faithfulness_score: float | None = None
    answer_relevance_score: float | None = None
    generated_answer: str | None = None


class BenchmarkReport(BaseModel):
    config_name: str
    k: int
    num_questions: int
    avg_recall_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    citation_valid_rate: float | None = None
    avg_citation_precision: float | None = None
    avg_faithfulness: float | None = None
    avg_answer_relevance: float | None = None
    per_question: list[QuestionEvalResult]
