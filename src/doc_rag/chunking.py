"""Sayfaları, orijinal metindeki konumlarını koruyarak parçalara böler.

Her chunk için `chunk.text == page.content[start_char:end_char]` garantilidir.
"""

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from doc_rag.schemas import Chunk, ChunkMetadata, DocumentPage

# Öncelik sırasıyla; hiçbiri bulunamazsa karakter sınırından kesilir.
SEPARATORS = ("\n\n", "\n", ". ", " ")

HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,3})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

Span = tuple[int, int]
Section = tuple[int, int, str | None]


def make_chunk_id(source: str, page: int | None, chunk_index: int) -> str:
    """Kaynak, sayfa ve indeksten deterministik 16 karakterlik SHA-256 özeti."""
    key = f"{source}\x00{page}\x00{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class BaseChunker(ABC):
    """Chunker'ların ortak arayüzü.

    `chunk_size` kesin üst sınır, `chunk_overlap` ise ardışık parçalar arasındaki
    en fazla ortak karakter sayısıdır (kelime başlangıcına hizalanır).
    `chunk_index` her sayfada sıfırdan başlar.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size pozitif olmalı: {chunk_size}")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                f"chunk_overlap 0 ile chunk_size-1 arasında olmalı: {chunk_overlap}"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk_pages(self, pages: list[DocumentPage]) -> list[Chunk]:
        """Sayfaları sırasıyla chunk listesine dönüştürür."""

    def _split_span(self, text: str, begin: int, end: int) -> Iterator[Span]:
        """`text[begin:end]` aralığını boşlukları kırpılmış parçalara böler."""
        while end > begin and text[end - 1].isspace():
            end -= 1

        start = begin
        covered = begin  # Şimdiye kadar bir parçaya girmiş son konum.
        while True:
            # Henüz kapsanmamış ilk görünür karakter.
            fresh = covered
            while fresh < end and text[fresh].isspace():
                fresh += 1
            if fresh >= end:
                return

            while text[start].isspace():
                start += 1
            if fresh >= start + self.chunk_size:
                start = fresh

            cut = self._find_cut(text, fresh, start + self.chunk_size, end)
            stop = cut
            while text[stop - 1].isspace():
                stop -= 1
            yield start, stop

            covered = stop
            start = self._next_start(text, start, stop)

    def _find_cut(self, text: str, fresh: int, limit: int, end: int) -> int:
        """Parçanın biteceği yeri seçer; sonuç her zaman `fresh`'ten büyüktür."""
        if end <= limit:
            return end
        for separator in SEPARATORS:
            index = text.rfind(separator, fresh, limit)
            if index != -1:
                return index + len(separator)
        return limit

    def _next_start(self, text: str, start: int, stop: int) -> int:
        """Overlap penceresindeki ilk kelime başlangıcını döndürür."""
        if self.chunk_overlap == 0:
            return stop
        lowest = max(stop - self.chunk_overlap, start + 1)
        for position in range(lowest, stop):
            if text[position - 1].isspace() and not text[position].isspace():
                return position
        # Pencerede kelime başı yok: boşluksuz uzun metinde karakterden örtüştür.
        window = text[lowest:stop]
        return stop if any(char.isspace() for char in window) else lowest

    def _build_chunks(
        self, page: DocumentPage, sections: list[Section]
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for begin, end, section in sections:
            for start, stop in self._split_span(page.content, begin, end):
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(page.source, page.page, index),
                        text=page.content[start:stop],
                        metadata=ChunkMetadata(
                            source=page.source,
                            page=page.page,
                            section=section,
                            start_char=start,
                            end_char=stop,
                            chunk_index=index,
                        ),
                    )
                )
        return chunks


class RecursiveCharacterChunker(BaseChunker):
    """Paragraf, satır, cümle, kelime ve karakter sınırı önceliğiyle böler."""

    def chunk_pages(self, pages: list[DocumentPage]) -> list[Chunk]:
        return [
            chunk
            for page in pages
            for chunk in self._build_chunks(page, [(0, len(page.content), None)])
        ]


class SectionAwareChunker(BaseChunker):
    """Markdown `#`/`##`/`###` bölümlerini ayrı ayrı böler.

    Parçalar ve overlap bölüm sınırını aşmaz. Başlıklar yalnızca `.md`
    kaynaklarında yorumlanır; diğerlerinde `section` None kalır.
    """

    def chunk_pages(self, pages: list[DocumentPage]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            if Path(page.source).suffix.lower() == ".md":
                sections = _parse_sections(page.content)
            else:
                sections = [(0, len(page.content), None)]
            chunks.extend(self._build_chunks(page, sections))
        return chunks


def _parse_sections(text: str) -> list[Section]:
    """Metni (başlangıç, bitiş, başlık yolu) aralıklarına ayırır."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (seviye, başlık)
    section_start = 0
    path: str | None = None
    fence: str | None = None  # Açık kod bloğunun işareti.
    offset = 0

    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        fence_match = FENCE_PATTERN.match(body)
        if fence is not None:
            # Kapanış: aynı karakter, en az aynı uzunluk, ardında metin yok.
            if (
                fence_match
                and fence_match[1].startswith(fence)
                and not fence_match[2].strip()
            ):
                fence = None
        elif fence_match:
            fence = fence_match[1]
        elif heading := HEADING_PATTERN.match(body):
            sections.append((section_start, offset, path))
            level = len(heading[1])
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading[2]))
            path = " > ".join(title for _, title in stack)
            section_start = offset
        offset += len(line)

    sections.append((section_start, len(text), path))
    return sections
