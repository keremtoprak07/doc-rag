from pathlib import Path

import pymupdf
import pytest

from doc_rag.chunking import (
    BaseChunker,
    RecursiveCharacterChunker,
    SectionAwareChunker,
)
from doc_rag.ingestion import load_directory, load_file
from doc_rag.schemas import Chunk, DocumentPage

CHUNKERS = [RecursiveCharacterChunker, SectionAwareChunker]

MARKDOWN = """Önsöz metni.

# Giriş

Giriş paragrafı.

## Kurulum

```bash
# bu bir başlık değil
uv sync
```

### Linux

Linux notları.

## Kullanım

Kullanım notları.

# Ek

Son bölüm.
"""

PROSE = "\n\n".join(
    f"Paragraf {i}. " + "Bu cümle deneme amaçlıdır. " * (i % 4 + 1) + "\nYeni satır."
    for i in range(20)
)


def make_pdf(path: Path, page_texts: list[str]) -> None:
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path)


def make_page(content: str, source: str = "doc.md") -> DocumentPage:
    return DocumentPage(source=source, page=None, content=content)


def assert_valid(page: DocumentPage, chunks: list[Chunk], chunk_size: int) -> None:
    """Boyut sınırı, dilimleme doğruluğu ve metin kaybı olmaması."""
    covered: set[int] = set()
    for chunk in chunks:
        start, end = chunk.metadata.start_char, chunk.metadata.end_char
        assert page.content[start:end] == chunk.text
        assert 0 < len(chunk.text) <= chunk_size
        assert chunk.text == chunk.text.strip()
        covered.update(range(start, end))
    missing = [
        i for i, char in enumerate(page.content) if not char.isspace() and i not in covered
    ]
    assert missing == []


# --- ingestion ---


@pytest.mark.parametrize("name", ["not.txt", "not.md", "NOT.TXT"])
def test_load_text_file(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text("Türkçe içerik: ığüşöç", encoding="utf-8")

    [page] = load_file(str(path))

    assert page.source == name
    assert page.page is None
    assert page.content == "Türkçe içerik: ığüşöç"
    assert page.metadata == {}


def test_load_text_file_strips_bom_and_skips_blank(tmp_path: Path) -> None:
    (tmp_path / "bom.md").write_text("# Başlık", encoding="utf-8-sig")
    (tmp_path / "blank.txt").write_text(" \n\n", encoding="utf-8")

    assert load_file(tmp_path / "bom.md")[0].content == "# Başlık"
    assert load_file(tmp_path / "blank.txt") == []


def test_load_pdf_pages_and_skips_empty(tmp_path: Path) -> None:
    path = tmp_path / "rapor.pdf"
    make_pdf(path, ["First page", "", "Third page"])

    pages = load_file(path)

    assert [page.page for page in pages] == [1, 3]
    assert [page.content.strip() for page in pages] == ["First page", "Third page"]
    assert all(page.source == "rapor.pdf" for page in pages)


def test_load_file_rejects_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "tablo.csv"
    path.write_text("a,b", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.csv"):
        load_file(path)


def test_load_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "yok.txt")


def test_load_directory_is_sorted_and_filtered(tmp_path: Path) -> None:
    (tmp_path / "c.txt").write_text("c", encoding="utf-8")
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    make_pdf(tmp_path / "b.pdf", ["one", "two"])
    (tmp_path / "ignored.csv").write_text("x", encoding="utf-8")
    nested = tmp_path / "alt"
    nested.mkdir()
    (nested / "d.txt").write_text("d", encoding="utf-8")

    pages = load_directory(tmp_path)

    assert [(page.source, page.page) for page in pages] == [
        ("a.md", None),
        ("b.pdf", 1),
        ("b.pdf", 2),
        ("c.txt", None),
    ]


def test_load_directory_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "yok")


# --- chunking: her iki chunker ---


@pytest.mark.parametrize("chunker_class", CHUNKERS)
@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(1, 0), (2, 1), (7, 3), (40, 0), (40, 39), (120, 30), (500, 80)],
)
@pytest.mark.parametrize(
    "content",
    [PROSE, MARKDOWN, "x" * 333, "ab" + " " * 90 + "cd. ef", "  \n baş ve son \n\n "],
)
def test_size_offsets_and_coverage(
    chunker_class: type[BaseChunker], chunk_size: int, chunk_overlap: int, content: str
) -> None:
    page = make_page(content)

    chunks = chunker_class(chunk_size, chunk_overlap).chunk_pages([page])

    assert_valid(page, chunks, chunk_size)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.metadata.start_char > previous.metadata.start_char
        assert current.metadata.end_char > previous.metadata.end_char
        shared = previous.metadata.end_char - current.metadata.start_char
        assert shared <= chunk_overlap


@pytest.mark.parametrize("chunker_class", CHUNKERS)
def test_overlap_is_applied(chunker_class: type[BaseChunker]) -> None:
    page = make_page("kelime " * 100)

    chunks = chunker_class(100, 30).chunk_pages([page])

    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        shared = previous.metadata.end_char - current.metadata.start_char
        assert 20 <= shared <= 30


@pytest.mark.parametrize("chunker_class", CHUNKERS)
def test_chunk_ids_and_metadata(chunker_class: type[BaseChunker]) -> None:
    pages = [
        DocumentPage(source="a.pdf", page=1, content="metin " * 50),
        DocumentPage(source="a.pdf", page=2, content="metin " * 50),
    ]
    chunker = chunker_class(60, 10)

    first, second = chunker.chunk_pages(pages), chunker.chunk_pages(pages)

    assert first == second
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    assert all(len(chunk.chunk_id) == 16 for chunk in first)
    for page in pages:
        own = [chunk for chunk in first if chunk.metadata.page == page.page]
        assert [chunk.metadata.chunk_index for chunk in own] == list(range(len(own)))
        assert all(chunk.metadata.source == "a.pdf" for chunk in own)
        assert_valid(page, own, 60)


@pytest.mark.parametrize("chunker_class", CHUNKERS)
@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_parameters(
    chunker_class: type[BaseChunker], size: int, overlap: int
) -> None:
    with pytest.raises(ValueError):
        chunker_class(size, overlap)


def test_base_chunker_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseChunker()  # type: ignore[abstract]


# --- chunking: ayırıcı önceliği ---


@pytest.mark.parametrize(
    ("content", "expected_first"),
    [
        ("bir iki\n\nüç dört\nbeş altı", "bir iki"),
        ("bir iki\nüç dört. beş altı", "bir iki"),
        ("bir iki. üç dört beş altı", "bir iki."),
        ("bir iki üç dört beş altı", "bir iki üç dört"),
        ("abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnopqr"),
    ],
)
def test_separator_priority(content: str, expected_first: str) -> None:
    chunks = RecursiveCharacterChunker(18, 0).chunk_pages([make_page(content)])

    assert chunks[0].text == expected_first


# --- chunking: bölüm hiyerarşisi ---


def test_section_hierarchy() -> None:
    page = make_page(MARKDOWN)

    chunks = SectionAwareChunker(500, 80).chunk_pages([page])

    assert [chunk.metadata.section for chunk in chunks] == [
        None,
        "Giriş",
        "Giriş > Kurulum",
        "Giriş > Kurulum > Linux",
        "Giriş > Kullanım",
        "Ek",
    ]
    assert "# bu bir başlık değil" in chunks[2].text
    assert_valid(page, chunks, 500)


def test_large_section_is_split_within_its_boundaries() -> None:
    page = make_page("# A\n\n" + "uzun metin " * 40 + "\n\n## B\n\nkısa")

    chunks = SectionAwareChunker(100, 20).chunk_pages([page])

    in_a = [chunk for chunk in chunks if chunk.metadata.section == "A"]
    assert len(in_a) > 1
    assert all("## B" not in chunk.text for chunk in in_a)
    assert chunks[-1].metadata.section == "A > B"
    assert chunks[-1].text == "## B\n\nkısa"
    assert_valid(page, chunks, 100)


def test_headings_are_ignored_outside_markdown() -> None:
    page = make_page("# yorum satırı\nkod", source="not.txt")

    chunks = SectionAwareChunker().chunk_pages([page])

    assert [chunk.metadata.section for chunk in chunks] == [None]
