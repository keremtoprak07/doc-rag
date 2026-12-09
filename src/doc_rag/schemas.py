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
