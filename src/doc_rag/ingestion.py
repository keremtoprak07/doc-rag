"""PDF, Markdown ve düz metin dosyalarını DocumentPage listesine dönüştürür."""

from pathlib import Path

import pymupdf

from doc_rag.schemas import DocumentPage

TEXT_EXTENSIONS = frozenset({".md", ".txt"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf"}


def load_file(file_path: str | Path) -> list[DocumentPage]:
    """Tek bir dosyayı yükler. Boş sayfalar ve boş dosyalar atlanır."""
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Desteklenmeyen dosya uzantısı: '{path.suffix}' ({path.name}). "
            f"Desteklenenler: {supported}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {path}")

    if extension == ".pdf":
        return _load_pdf(path)

    # utf-8-sig: BOM varsa ilk başlığın tanınmasını engellemesin.
    content = path.read_text(encoding="utf-8-sig")
    if not content.strip():
        return []
    return [DocumentPage(source=path.name, page=None, content=content)]


def load_directory(dir_path: str | Path) -> list[DocumentPage]:
    """Klasördeki (alt klasörler hariç) desteklenen dosyaları ada göre sıralı yükler."""
    directory = Path(dir_path)
    if not directory.is_dir():
        raise NotADirectoryError(f"Klasör bulunamadı: {directory}")

    pages: list[DocumentPage] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            pages.extend(load_file(path))
    return pages


def _load_pdf(path: Path) -> list[DocumentPage]:
    with pymupdf.open(path) as document:
        texts = [page.get_text() for page in document]
    return [
        DocumentPage(source=path.name, page=number, content=text)
        for number, text in enumerate(texts, start=1)
        if text.strip()
    ]
