"""Chunk'ları vektör (ChromaDB) ve kelime (BM25) indekslerine yazar."""

import json
import os
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from doc_rag.embeddings import BaseEmbedder, normalize_text
from doc_rag.schemas import Chunk, ChunkMetadata, IndexStats

# ChromaDB metadata'da None kabul etmez; page 1-tabanlı olduğu için -1 boştadır.
NO_PAGE = -1


def tokenize_text(text: str) -> list[str]:
    """Küçük harfli, noktalamasız kelime listesi (Türkçe karakterler korunur)."""
    return re.findall(r"\w+", normalize_text(text))


def _unique_by_id(chunks: list[Chunk]) -> list[Chunk]:
    """Aynı chunk_id birden fazla gelirse sonuncusu geçerlidir."""
    return list({chunk.chunk_id: chunk for chunk in chunks}.values())


def _sort_key(chunk: Chunk) -> tuple[str, int, int]:
    metadata = chunk.metadata
    return metadata.source, metadata.page or 0, metadata.chunk_index


def _to_chroma_metadata(metadata: ChunkMetadata) -> dict[str, str | int]:
    # Alanlar atlanmaz: upsert eski metadata ile birleştiği için eski değer kalabilir.
    return {
        "source": metadata.source,
        "page": NO_PAGE if metadata.page is None else metadata.page,
        # JSON ile None ("null") ve boş başlık ('""') ayrışır.
        "section": json.dumps(metadata.section, ensure_ascii=False),
        "start_char": metadata.start_char,
        "end_char": metadata.end_char,
        "chunk_index": metadata.chunk_index,
    }


def _from_chroma_metadata(raw: dict) -> ChunkMetadata:
    page = raw["page"]
    return ChunkMetadata.model_validate(
        {
            **raw,
            "page": None if page == NO_PAGE else page,
            "section": json.loads(raw["section"]),
        }
    )


def check_top_k(top_k: int) -> None:
    if top_k < 1:
        raise ValueError(f"top_k en az 1 olmalı: {top_k}")


def _chunks_from_result(
    ids: list[str], documents: list[str], metadatas: list[dict]
) -> list[Chunk]:
    return [
        Chunk(chunk_id=chunk_id, text=text, metadata=_from_chroma_metadata(raw))
        for chunk_id, text, raw in zip(ids, documents, metadatas)
    ]


class ChromaVectorStore:
    """Cosine mesafeli, diskte kalıcı vektör deposu."""

    def __init__(
        self, persist_dir: str | Path, collection_name: str = "doc_rag"
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # Vektörler her zaman dışarıdan verilir.
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunk sayısı ({len(chunks)}) ile embedding sayısı "
                f"({len(embeddings)}) eşit olmalı"
            )
        pairs = list(
            {c.chunk_id: (c, e) for c, e in zip(chunks, embeddings)}.values()
        )
        batch_size = self._client.get_max_batch_size()
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset : offset + batch_size]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk, _ in batch],
                embeddings=[embedding for _, embedding in batch],
                documents=[chunk.text for chunk, _ in batch],
                metadatas=[_to_chroma_metadata(chunk.metadata) for chunk, _ in batch],
            )

    def delete_by_source(self, source: str) -> None:
        """Bir kaynak dosyaya ait tüm kayıtları siler."""
        self._collection.delete(where={"source": source})

    def count(self) -> int:
        return self._collection.count()

    def sources(self) -> set[str]:
        """İndekste en az bir chunk'ı olan kaynak dosya adları."""
        result = self._collection.get(include=["metadatas"])
        return {metadata["source"] for metadata in result["metadatas"]}

    def get_all_chunks(self) -> list[Chunk]:
        """Tüm chunk'lar; kaynak, sayfa ve indekse göre sıralı."""
        result = self._collection.get(include=["documents", "metadatas"])
        return sorted(
            _chunks_from_result(result["ids"], result["documents"], result["metadatas"]),
            key=_sort_key,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Cosine benzerliğine (1 - mesafe) göre azalan sırada en iyi `top_k` chunk."""
        check_top_k(top_k)
        total = self._collection.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            where={"source": source_filter} if source_filter is not None else None,
            include=["documents", "metadatas", "distances"],
        )
        chunks = _chunks_from_result(
            result["ids"][0], result["documents"][0], result["metadatas"][0]
        )
        return [
            (chunk, 1.0 - distance)
            for chunk, distance in zip(chunks, result["distances"][0])
        ]


class BM25Index:
    """JSON dosyasında saklanan BM25 kelime indeksi."""

    def __init__(self, persist_path: str | Path) -> None:
        self.persist_path = Path(persist_path)
        self._chunks: dict[str, Chunk] = {}
        if self.persist_path.exists():
            records = json.loads(self.persist_path.read_text(encoding="utf-8"))
            for record in records:
                chunk = Chunk.model_validate(record)
                self._chunks[chunk.chunk_id] = chunk
        self._rebuild()

    @property
    def chunks(self) -> list[Chunk]:
        """`bm25` skorlarıyla aynı sırada."""
        return list(self._chunks.values())

    @property
    def bm25(self) -> BM25Okapi | None:
        """İndekste hiç kelime yoksa None."""
        return self._bm25

    def count(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        updated = self._chunks | {chunk.chunk_id: chunk for chunk in chunks}
        self._save(list(updated.values()))
        self._chunks = updated
        self._rebuild()

    def delete_by_source(self, source: str) -> None:
        """Bir kaynak dosyaya ait tüm kayıtları siler ve indeksi yeniden kurar."""
        remaining = {
            chunk_id: chunk
            for chunk_id, chunk in self._chunks.items()
            if chunk.metadata.source != source
        }
        if len(remaining) == len(self._chunks):
            return
        self._save(list(remaining.values()))
        self._chunks = remaining
        self._rebuild()

    def sources(self) -> set[str]:
        return {chunk.metadata.source for chunk in self._chunks.values()}

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """BM25 skoruna göre azalan sırada en iyi `top_k` chunk.

        Yalnızca sorgudaki en az bir kelimeyi içeren chunk'lar döner. Skor işaretine
        bakılmaz: çok küçük korpuslarda rank_bm25 eşleşmeler için de 0 veya negatif
        skor üretebilir.
        """
        check_top_k(top_k)
        query_tokens = set(tokenize_text(query_text))
        if self._bm25 is None or not query_tokens:
            return []
        scores = self._bm25.get_scores(list(query_tokens))
        matches = [
            (chunk, float(score))
            for chunk, tokens, score in zip(self._chunks.values(), self._corpus, scores)
            if not query_tokens.isdisjoint(tokens)
            and (source_filter is None or chunk.metadata.source == source_filter)
        ]
        matches.sort(key=lambda match: match[1], reverse=True)  # Kararlı sıralama
        return matches[:top_k]

    def _rebuild(self) -> None:
        self._corpus = [tokenize_text(chunk.text) for chunk in self._chunks.values()]
        # BM25Okapi tamamen boş korpusta sıfıra bölme hatası verir.
        self._bm25 = BM25Okapi(self._corpus) if any(self._corpus) else None

    def _save(self, chunks: list[Chunk]) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            [chunk.model_dump() for chunk in chunks], ensure_ascii=False
        )
        # Yarıda kesilen yazma mevcut indeksi bozmasın.
        temporary = self.persist_path.with_name(self.persist_path.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, self.persist_path)


class DocumentIndexer:
    """Vektör ve BM25 indekslerini birlikte günceller."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        persist_dir: str | Path,
        collection_name: str = "doc_rag",
    ) -> None:
        self.embedder = embedder
        self.vector_store = ChromaVectorStore(persist_dir, collection_name)
        self.bm25_index = BM25Index(Path(persist_dir) / f"{collection_name}_bm25.json")

    def index_chunks(self, chunks: list[Chunk]) -> IndexStats:
        """Gelen kaynakların eski kayıtlarını silip yeni chunk'ları yazar.

        Bir kaynağın tüm chunk'ları aynı çağrıda verilmelidir; aksi halde
        verilmeyen chunk'lar silinir.
        """
        unique = _unique_by_id(chunks)
        if unique:
            # Embedding hata verirse eski kayıtlar silinmeden kalır.
            embeddings = self.embedder.embed_texts([chunk.text for chunk in unique])
            for source in sorted({chunk.metadata.source for chunk in unique}):
                self.vector_store.delete_by_source(source)
                self.bm25_index.delete_by_source(source)
            self.vector_store.upsert(unique, embeddings)
            self.bm25_index.upsert(unique)
        return IndexStats(
            indexed_chunks=len(unique),
            total_vector_count=self.vector_store.count(),
            total_bm25_count=self.bm25_index.count(),
        )

    def prune_missing_sources(self, active_sources: set[str]) -> list[str]:
        """`active_sources` içinde olmayan kaynakları iki indeksten de siler.

        Silinen kaynak adlarını sıralı döndürür. Diskten silinen dosyaların
        indekste kalmasını önler; `index_chunks` bunu kendiliğinden yapmaz.
        """
        stale = sorted(
            (self.vector_store.sources() | self.bm25_index.sources()) - active_sources
        )
        for source in stale:
            self.vector_store.delete_by_source(source)
            self.bm25_index.delete_by_source(source)
        return stale
