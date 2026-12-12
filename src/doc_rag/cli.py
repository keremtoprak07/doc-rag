"""doc-rag komut satırı arayüzü: index, ask ve eval alt komutları."""

import argparse
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from chromadb.errors import ChromaError

from doc_rag.chunking import BaseChunker, RecursiveCharacterChunker, SectionAwareChunker
from doc_rag.embeddings import BaseEmbedder, HashEmbedder, SentenceTransformerEmbedder
from doc_rag.evaluation import (
    LLMJudge,
    RAGEvaluator,
    format_comparison_table,
    load_golden_dataset,
)
from doc_rag.generation import LLMError, OpenAICompatibleLLMClient, RAGGenerator
from doc_rag.indexing import DocumentIndexer
from doc_rag.ingestion import load_directory
from doc_rag.schemas import Citation, IndexStats, SearchResult
from doc_rag.searching import (
    BaseRetriever,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
)

SNIPPET_LENGTH = 200


class CliError(Exception):
    """Kullanıcıya düzeltilebilir bir hata olarak gösterilen durum."""


def _add_index_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--persist-dir", default=".rag_index")
    parser.add_argument("--collection", default="doc_rag")


def _add_embedder_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedder", choices=["hash", "bge-m3"], default="hash")
    parser.add_argument("--model-name", default="BAAI/bge-m3")


def _add_llm_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=60.0,
        help="LLM isteği zaman aşımı (sn); CPU'da çalışan yerel modeller için artırın",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="doc-rag", description="Atıf doğrulamalı, ölçülebilir RAG boru hattı."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Dokümanları yükle, parçala ve indeksle")
    index.add_argument("--data-dir", default="data/raw")
    _add_index_options(index)
    index.add_argument("--chunker", choices=["section", "recursive"], default="section")
    index.add_argument("--chunk-size", type=int, default=500)
    index.add_argument("--chunk-overlap", type=int, default=80)
    index.add_argument(
        "--prune",
        action="store_true",
        help="--data-dir içinde artık bulunmayan dosyaları indeksten sil",
    )
    _add_embedder_options(index)
    index.set_defaults(handler=_run_index)

    ask = commands.add_parser("ask", help="Soru sor veya yalnızca arama yap")
    ask.add_argument("query")
    _add_index_options(ask)
    ask.add_argument(
        "--retriever", choices=["dense", "bm25", "hybrid"], default="hybrid"
    )
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--source", help="Yalnızca bu dosyadan sonuç getir")
    _add_embedder_options(ask)
    ask.add_argument(
        "--retrieval-only",
        action="store_true",
        help="LLM çağırmadan getirilen chunk'ları yazdır",
    )
    _add_llm_options(ask)
    ask.set_defaults(handler=_run_ask)

    evaluate = commands.add_parser("eval", help="Retriever yapılandırmalarını kıyasla")
    evaluate.add_argument("--dataset", default="data/eval/golden_qa.json")
    _add_index_options(evaluate)
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument(
        "--retrievers",
        nargs="+",
        choices=["dense", "bm25", "hybrid"],
        default=["dense", "bm25", "hybrid"],
        help="Kıyaslanacak retriever'lar (örn. yalnızca hybrid ile daha kısa --e2e)",
    )
    _add_embedder_options(evaluate)
    evaluate.add_argument(
        "--e2e",
        action="store_true",
        help="Yanıt üretimi ve LLM hakemi ile uçtan uca değerlendir",
    )
    _add_llm_options(evaluate)
    evaluate.set_defaults(handler=_run_eval)
    return parser


def _make_embedder(args: argparse.Namespace) -> BaseEmbedder:
    if args.embedder == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(args.model_name)


def _open_index(args: argparse.Namespace) -> DocumentIndexer:
    """Var olan bir indeksi açar; yoksa klasör oluşturmadan hata verir."""
    persist_dir = Path(args.persist_dir)
    if not persist_dir.is_dir():
        raise CliError(
            f"İndeks klasörü bulunamadı: {persist_dir}. "
            "Önce 'doc-rag index' komutunu çalıştırın."
        )
    indexer = DocumentIndexer(_make_embedder(args), persist_dir, args.collection)
    if indexer.vector_store.count() == 0:
        raise CliError(
            f"'{args.collection}' koleksiyonu boş ({persist_dir}). "
            "Önce 'doc-rag index' komutunu çalıştırın."
        )
    return indexer


def _make_retrievers(indexer: DocumentIndexer) -> dict[str, BaseRetriever]:
    dense = DenseRetriever(indexer.vector_store, indexer.embedder)
    bm25 = BM25Retriever(indexer.bm25_index)
    return {"dense": dense, "bm25": bm25, "hybrid": HybridRetriever(dense, bm25)}


def _make_llm(args: argparse.Namespace) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        model=args.llm_model,
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.llm_timeout,
    )


def _run_index(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise CliError(f"Veri klasörü bulunamadı: {data_dir}")
    pages = load_directory(data_dir)
    if not pages:
        raise CliError(
            f"{data_dir} içinde desteklenen doküman bulunamadı (.pdf, .md, .txt)."
        )

    chunker_class: type[BaseChunker] = (
        SectionAwareChunker if args.chunker == "section" else RecursiveCharacterChunker
    )
    chunker = chunker_class(args.chunk_size, args.chunk_overlap)
    chunks = chunker.chunk_pages(pages)

    indexer = DocumentIndexer(_make_embedder(args), args.persist_dir, args.collection)
    stats = indexer.index_chunks(chunks)
    pruned = (
        indexer.prune_missing_sources({page.source for page in pages}) if args.prune else []
    )
    if pruned:
        stats = IndexStats(
            indexed_chunks=stats.indexed_chunks,
            total_vector_count=indexer.vector_store.count(),
            total_bm25_count=indexer.bm25_index.count(),
        )

    embedder = args.embedder if args.embedder == "hash" else f"{args.embedder} ({args.model_name})"
    print(f"Yüklenen sayfa:    {len(pages)}")
    print(f"Üretilen chunk:    {len(chunks)} ({args.chunker})")
    print(f"Embedder:          {embedder}")
    print(f"Toplam vektör:     {stats.total_vector_count}")
    print(f"Toplam BM25 kaydı: {stats.total_bm25_count}")
    if args.prune:
        print(f"Silinen kaynak:    {', '.join(pruned) if pruned else '-'}")
    return 0


def _location(source: str, page: int | None, section: str | None) -> str:
    return f"Kaynak: {source} | Sayfa: {'-' if page is None else page} | Bölüm: {section or '-'}"


def _format_components(result: SearchResult) -> str:
    return ", ".join(
        f"{name}={int(value) if name.endswith('_rank') else format(value, '.4f')}"
        for name, value in result.component_scores.items()
    )


def _print_results(results: list[SearchResult]) -> None:
    if not results:
        print("Sonuç bulunamadı.")
    for result in results:
        metadata = result.chunk.metadata
        print(f"[{result.rank}] skor={result.score:.4f} ({result.retriever})")
        print(f"    {_location(metadata.source, metadata.page, metadata.section)}")
        if result.component_scores:
            print(f"    component_scores: {_format_components(result)}")
        snippet = " ".join(result.chunk.text.split())
        if len(snippet) > SNIPPET_LENGTH:
            snippet = snippet[:SNIPPET_LENGTH] + "…"
        print(f"    {snippet}")


def _print_citations(citations: list[Citation]) -> None:
    for citation in citations:
        location = _location(citation.source, citation.page, citation.section)
        print(f"  [{citation.index}] {location}")


def _run_ask(args: argparse.Namespace) -> int:
    indexer = _open_index(args)
    retriever = _make_retrievers(indexer)[args.retriever]

    if args.retrieval_only:
        _print_results(retriever.search(args.query, args.top_k, args.source))
        return 0

    with closing(_make_llm(args)) as llm:
        generator = RAGGenerator(retriever, llm, top_k=args.top_k)
        result = generator.answer(args.query, source_filter=args.source)

    verification = result.verification
    print(result.answer)
    print("\nKaynaklar:")
    if result.citations:
        _print_citations(result.citations)
    else:
        print("  (atıf yok)")
    print("\nDoğrulama:")
    print(f"  is_valid: {verification.is_valid}")
    print(f"  has_sufficient_evidence: {verification.has_sufficient_evidence}")
    if verification.invalid_indices:
        print(f"  invalid_indices: {verification.invalid_indices}")
    if verification.uncited_sentences:
        print("  uncited_sentences:")
        for sentence in verification.uncited_sentences:
            print(f"    - {sentence}")
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise CliError(f"Altın veri seti bulunamadı: {dataset_path}")
    dataset = load_golden_dataset(dataset_path)
    available = _make_retrievers(_open_index(args))
    retrievers = {name: available[name] for name in dict.fromkeys(args.retrievers)}

    if args.e2e:
        with closing(_make_llm(args)) as llm:
            evaluator = RAGEvaluator(args.top_k, judge=LLMJudge(llm))
            reports = [
                evaluator.evaluate_end_to_end(
                    RAGGenerator(retriever, llm, top_k=args.top_k), dataset, name
                )
                for name, retriever in retrievers.items()
            ]
    else:
        evaluator = RAGEvaluator(args.top_k)
        reports = [
            evaluator.evaluate_retrieval(retriever, dataset, name)
            for name, retriever in retrievers.items()
        ]

    mode = "uçtan uca" if args.e2e else "retrieval"
    print(f"Değerlendirme ({mode}): {len(dataset)} soru, k={args.top_k}\n")
    print(format_comparison_table(reports))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Çıkış kodu: 0 başarı, 1 hata (geçersiz kullanım argparse ile 2)."""
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (CliError, LLMError, ChromaError, OSError, ValueError) as error:
        print(f"Hata: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
