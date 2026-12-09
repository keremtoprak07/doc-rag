import json
import math
from pathlib import Path

import pytest

from doc_rag.embeddings import HashEmbedder
from doc_rag.evaluation import (
    JudgeError,
    LLMJudge,
    RAGEvaluator,
    compute_citation_precision,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    format_comparison_table,
    is_relevant_result,
    load_golden_dataset,
)
from doc_rag.generation import INSUFFICIENT_EVIDENCE_TEXT, BaseLLMClient, RAGGenerator
from doc_rag.indexing import DocumentIndexer
from doc_rag.schemas import (
    Chunk,
    ChunkMetadata,
    Citation,
    CitationVerification,
    EvalExample,
    GeneratedAnswer,
    SearchResult,
)
from doc_rag.searching import (
    BaseRetriever,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
)

IDCG_TWO = 1 + 1 / math.log2(3)  # İki alakalı sonucun ideal DCG'si


def make_chunk(chunk_id: str, text: str, source: str, page: int | None = None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source=source, page=page, start_char=0, end_char=len(text), chunk_index=0
        ),
    )


def make_results(sources: list[str], pages: list[int | None] | None = None) -> list[SearchResult]:
    pages = pages or [None] * len(sources)
    return [
        SearchResult(
            chunk=make_chunk(f"c{rank}", f"metin {rank}", source, page),
            score=1.0,
            rank=rank,
            retriever="hybrid",
        )
        for rank, (source, page) in enumerate(zip(sources, pages), start=1)
    ]


def example(*sources: str, pages: list[int] | None = None, qid: str = "q") -> EvalExample:
    return EvalExample(
        question_id=qid, question="soru?", expected_sources=list(sources), expected_pages=pages
    )


# --- Veri seti ve alaka ---


def test_load_golden_dataset(tmp_path: Path) -> None:
    path = tmp_path / "altin.json"
    path.write_text(
        json.dumps(
            [
                {"question_id": "1", "question": "Kurulum nasıl?",
                 "expected_sources": ["mimari.md"], "expected_pages": [2]},
                {"question_id": "2", "question": "Şifre?", "expected_sources": [],
                 "reference_answer": "Yok"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    examples = load_golden_dataset(path)

    assert [e.question_id for e in examples] == ["1", "2"]
    assert examples[0].expected_pages == [2] and examples[1].expected_pages is None
    assert examples[1].reference_answer == "Yok"


def test_load_golden_dataset_rejects_bad_files(tmp_path: Path) -> None:
    duplicate = tmp_path / "dup.json"
    duplicate.write_text(
        json.dumps([{"question_id": "1", "question": "a", "expected_sources": []}] * 2),
        encoding="utf-8",
    )
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps([{"question": "a"}]), encoding="utf-8")

    with pytest.raises(ValueError, match="Yinelenen"):
        load_golden_dataset(duplicate)
    with pytest.raises(ValueError):
        load_golden_dataset(invalid)


def test_is_relevant_result() -> None:
    [on_page, off_page, other] = make_results(["a.md", "a.md", "b.md"], [2, 5, 2])

    by_source = example("a.md")
    by_page = example("a.md", pages=[2, 3])

    assert [is_relevant_result(r, by_source) for r in (on_page, off_page, other)] == [True, True, False]
    assert [is_relevant_result(r, by_page) for r in (on_page, off_page, other)] == [True, False, False]
    assert is_relevant_result(make_results(["a.md"])[0], by_page) is False  # Sayfası yok
    assert is_relevant_result(off_page, example("a.md", pages=[])) is True  # Boş = belirtilmedi


# --- Retrieval metrikleri (elle hesaplanmış) ---


def test_hit_at_rank_one() -> None:
    results, ex = make_results(["a.md", "x.md", "y.md"]), example("a.md")

    assert compute_recall_at_k(results, ex, 3) == 1.0
    assert compute_mrr(results, ex, 3) == 1.0
    assert compute_ndcg_at_k(results, ex, 3) == pytest.approx(1.0)


def test_hit_at_rank_three() -> None:
    results, ex = make_results(["x.md", "y.md", "a.md"]), example("a.md")

    assert compute_recall_at_k(results, ex, 3) == 1.0
    assert compute_mrr(results, ex, 3) == pytest.approx(1 / 3)
    assert compute_ndcg_at_k(results, ex, 3) == pytest.approx(0.5)  # (1/log2 4) / 1


def test_partial_hit_with_multiple_sources() -> None:
    results, ex = make_results(["a.md", "x.md", "b.md"]), example("a.md", "b.md")

    assert compute_recall_at_k(results, ex, 2) == 0.5
    assert compute_ndcg_at_k(results, ex, 2) == pytest.approx(1 / IDCG_TWO)
    assert compute_recall_at_k(results, ex, 3) == 1.0
    assert compute_ndcg_at_k(results, ex, 3) == pytest.approx(1.5 / IDCG_TWO)
    only_a = make_results(["a.md", "x.md", "y.md"])
    assert compute_recall_at_k(only_a, ex, 3) == 0.5


def test_zero_hits_and_cutoff() -> None:
    ex = example("a.md")
    miss = make_results(["x.md", "y.md", "z.md"])
    late = make_results(["x.md", "y.md", "z.md", "a.md"])

    for results in (miss, late):
        assert compute_recall_at_k(results, ex, 3) == 0.0
        assert compute_mrr(results, ex, 3) == 0.0
        assert compute_ndcg_at_k(results, ex, 3) == 0.0
    assert compute_mrr(late, ex, 4) == 0.25
    assert compute_recall_at_k([], ex, 3) == 0.0


def test_repeated_source_counts_once_and_ndcg_is_bounded() -> None:
    results = make_results(["a.md", "a.md", "a.md"])

    assert compute_ndcg_at_k(results, example("a.md"), 3) == pytest.approx(1.0)
    assert compute_ndcg_at_k(results, example("a.md", "b.md"), 3) == pytest.approx(1 / IDCG_TWO)


def test_pages_affect_metrics() -> None:
    results = make_results(["a.md", "a.md"], [1, 2])
    ex = example("a.md", pages=[2])

    assert compute_mrr(results, ex, 2) == 0.5
    assert compute_ndcg_at_k(results, ex, 2) == pytest.approx(1 / math.log2(3))


def test_empty_expected_sources_and_invalid_k() -> None:
    results, ex = make_results(["a.md"]), example()

    assert compute_recall_at_k(results, ex, 1) == 1.0
    assert compute_mrr(results, ex, 1) == 0.0
    assert compute_ndcg_at_k(results, ex, 1) == 0.0
    for metric in (compute_recall_at_k, compute_mrr, compute_ndcg_at_k):
        with pytest.raises(ValueError):
            metric(results, ex, 0)


# --- Atıf kesinliği ---


def make_answer(
    citations: list[tuple[str, int | None]],
    sufficient: bool = True,
    results: list[SearchResult] | None = None,
    text: str = "Yanıt [1].",
) -> GeneratedAnswer:
    return GeneratedAnswer(
        query="soru?",
        answer=text if sufficient else INSUFFICIENT_EVIDENCE_TEXT,
        citations=[
            Citation(index=i, chunk_id=f"c{i}", source=source, page=page)
            for i, (source, page) in enumerate(citations, start=1)
        ],
        verification=CitationVerification(
            is_valid=True, used_indices=[], invalid_indices=[],
            uncited_sentences=[], has_sufficient_evidence=sufficient,
        ),
        retrieved_chunks=results or [],
    )


def test_citation_precision() -> None:
    ex = example("a.md")

    assert compute_citation_precision(make_answer([("a.md", None), ("a.md", 4)]), ex) == 1.0
    assert compute_citation_precision(make_answer([("a.md", None), ("x.md", None)]), ex) == 0.5
    assert compute_citation_precision(make_answer([("x.md", None)]), ex) == 0.0


def test_citation_precision_with_pages() -> None:
    answer = make_answer([("a.md", 2), ("a.md", 9)])

    assert compute_citation_precision(answer, example("a.md", pages=[2])) == 0.5


def test_citation_precision_for_missing_citations() -> None:
    ex = example("a.md")

    assert compute_citation_precision(make_answer([], sufficient=False), ex) == 1.0
    assert compute_citation_precision(make_answer([], sufficient=True), ex) == 0.0


# --- LLMJudge ---


class FakeLLMClient(BaseLLMClient):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


@pytest.mark.parametrize("reply", [
    '{"faithfulness": 0.75, "answer_relevance": 0.5}',
    '```json\n{"faithfulness": 0.75, "answer_relevance": 0.5}\n```',
    '```\n{"faithfulness": 0.75, "answer_relevance": 0.5}\n```',
    'İşte puanlar:\n{"faithfulness": 0.75, "answer_relevance": 0.5}\nBaşka bir şey.',
])
def test_judge_parses_json_variants(reply: str) -> None:
    llm = FakeLLMClient(reply)
    answer = make_answer([("a.md", None)], results=make_results(["a.md"]), text="Yanıt metni [1].")

    assert LLMJudge(llm).evaluate("Soru metni?", answer) == (0.75, 0.5)

    system_prompt, user_prompt = llm.calls[0]
    assert "faithfulness" in system_prompt and "answer_relevance" in system_prompt
    assert "Soru metni?" in user_prompt and "Yanıt metni [1]." in user_prompt
    assert "metin 1" in user_prompt  # Bağlam parçası


def test_judge_clamps_scores() -> None:
    judge = LLMJudge(FakeLLMClient('{"faithfulness": 1.7, "answer_relevance": -3}'))

    assert judge.evaluate("s", make_answer([])) == (1.0, 0.0)


@pytest.mark.parametrize("reply", [
    "json değil",
    "[1, 2]",
    '{"faithfulness": 0.5}',
    '{"faithfulness": "yüksek", "answer_relevance": 1}',
    '{"faithfulness": true, "answer_relevance": 1}',
])
def test_judge_rejects_malformed_replies(reply: str) -> None:
    with pytest.raises(JudgeError):
        LLMJudge(FakeLLMClient(reply)).evaluate("s", make_answer([]))


# --- Çok dokümanlı küçük veri seti üzerinde uçtan uca ---

CHUNKS = [
    make_chunk("kedi", "kedi evde uyuyor", "hayvanlar.md"),
    make_chunk("kopek", "köpek bahçede koşuyor", "hayvanlar.md"),
    make_chunk("elma-agac", "kırmızı elma ağaçta olgunlaştı", "meyve.md"),
    make_chunk("muz", "muz sarı bir meyvedir", "meyve.md"),
    make_chunk("python", "python bir programlama dilidir", "teknoloji.md"),
    make_chunk("elma-tel", "elma yeni bir telefon çıkardı", "teknoloji.md"),
]

DATASET = [
    EvalExample(question_id="1", question="kırmızı elma ne renk", expected_sources=["meyve.md"]),
    EvalExample(question_id="2", question="python programlama", expected_sources=["teknoloji.md"]),
    EvalExample(question_id="3", question="köpek koşuyor", expected_sources=["hayvanlar.md"]),
]


@pytest.fixture
def retrievers(tmp_path: Path) -> dict[str, BaseRetriever]:
    embedder = HashEmbedder(512)
    indexer = DocumentIndexer(embedder, tmp_path)
    indexer.index_chunks(CHUNKS)
    dense = DenseRetriever(indexer.vector_store, embedder)
    bm25 = BM25Retriever(indexer.bm25_index)
    return {"dense": dense, "bm25": bm25, "hybrid": HybridRetriever(dense, bm25)}


def test_evaluate_retrieval_for_each_retriever(retrievers: dict[str, BaseRetriever]) -> None:
    evaluator = RAGEvaluator(top_k=3)

    reports = [evaluator.evaluate_retrieval(r, DATASET, name) for name, r in retrievers.items()]

    for report in reports:
        assert report.k == 3 and report.num_questions == 3
        assert report.avg_recall_at_k == report.avg_mrr == report.avg_ndcg_at_k == pytest.approx(1.0)
        assert report.citation_valid_rate is None
        assert report.avg_citation_precision is None and report.avg_faithfulness is None
        assert [q.question_id for q in report.per_question] == ["1", "2", "3"]
        assert report.per_question[0].generated_answer is None
        assert report.per_question[0].retrieval.k == 3
    assert [r.config_name for r in reports] == ["dense", "bm25", "hybrid"]


def test_evaluate_retrieval_averages_mixed_outcomes() -> None:
    class FixedRetriever(BaseRetriever):
        def search(self, query: str, top_k: int = 5, source_filter: str | None = None):
            return make_results(["a.md", "x.md"] if query == "hit" else ["x.md", "a.md"])

    dataset = [
        EvalExample(question_id="1", question="hit", expected_sources=["a.md"]),
        EvalExample(question_id="2", question="miss", expected_sources=["a.md"]),
    ]

    report = RAGEvaluator(top_k=2).evaluate_retrieval(FixedRetriever(), dataset)

    assert report.config_name == "retrieval"
    assert report.avg_mrr == pytest.approx(0.75)
    assert report.avg_ndcg_at_k == pytest.approx((1 + 1 / math.log2(3)) / 2)


def test_evaluate_end_to_end_with_judge(retrievers: dict[str, BaseRetriever]) -> None:
    judge_llm = FakeLLMClient('```json\n{"faithfulness": 0.8, "answer_relevance": 1.4}\n```')
    evaluator = RAGEvaluator(top_k=3, judge=LLMJudge(judge_llm))
    reports = []

    for name, retriever in retrievers.items():
        generator = RAGGenerator(retriever, FakeLLMClient("Bilgi şöyledir [1]."))
        reports.append(evaluator.evaluate_end_to_end(generator, DATASET, name))

    for report in reports:
        assert report.avg_recall_at_k == pytest.approx(1.0)
        assert report.citation_valid_rate == 1.0
        assert report.avg_citation_precision == 1.0
        assert report.avg_faithfulness == pytest.approx(0.8)
        assert report.avg_answer_relevance == 1.0  # 1.4 → 1.0
        assert report.per_question[0].generated_answer == "Bilgi şöyledir [1]."
        assert report.per_question[0].citation_valid is True
    assert len(judge_llm.calls) == 9

    table = format_comparison_table(reports)
    lines = table.splitlines()
    assert len(lines) == 2 + 3
    assert [c.strip() for c in lines[0].strip("|").split("|")] == [
        "Config", "Recall@K", "MRR", "nDCG@K",
        "Citation Valid", "Citation Prec.", "Faithfulness", "Relevance",
    ]
    assert set(lines[1].replace("|", "").replace(" ", "")) == {"-"}
    for line, name in zip(lines[2:], retrievers):
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells == [name, "1.000", "1.000", "1.000", "1.000", "1.000", "0.800", "1.000"]


def test_evaluate_end_to_end_without_judge_and_table_placeholders(
    retrievers: dict[str, BaseRetriever],
) -> None:
    generator = RAGGenerator(retrievers["bm25"], FakeLLMClient("Atıfsız yanıt."))

    report = RAGEvaluator(top_k=3).evaluate_end_to_end(generator, DATASET)

    assert report.config_name == "e2e"
    assert report.citation_valid_rate == 0.0
    assert report.avg_citation_precision == 0.0  # Kanıt var denmiş ama atıf yok
    assert report.avg_faithfulness is None and report.avg_answer_relevance is None
    row = format_comparison_table([report]).splitlines()[2]
    assert [c.strip() for c in row.strip("|").split("|")][-2:] == ["-", "-"]


def test_judge_is_skipped_for_refusals_and_failures_do_not_abort(
    retrievers: dict[str, BaseRetriever], caplog: pytest.LogCaptureFixture
) -> None:
    judge_llm = FakeLLMClient("hakem bozuk")
    evaluator = RAGEvaluator(top_k=3, judge=LLMJudge(judge_llm))
    dataset = DATASET + [
        EvalExample(question_id="4", question="zzzz", expected_sources=[])
    ]

    class RefusingLLM(FakeLLMClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return INSUFFICIENT_EVIDENCE_TEXT if "zzzz" in user_prompt else "Bilgi [1]."

    generator = RAGGenerator(retrievers["bm25"], RefusingLLM(""))
    with caplog.at_level("WARNING"):
        report = evaluator.evaluate_end_to_end(generator, dataset)

    assert report.num_questions == 4
    assert report.avg_faithfulness is None  # Hakem 3 soruda bozuk, 1 soru ret
    assert len(judge_llm.calls) == 3
    assert caplog.text.count("puan veremedi") == 3
    refusal = report.per_question[3]
    assert refusal.citation_precision == 1.0 and refusal.generated_answer == INSUFFICIENT_EVIDENCE_TEXT


def test_evaluator_validation(retrievers: dict[str, BaseRetriever]) -> None:
    with pytest.raises(ValueError):
        RAGEvaluator(top_k=0)
    with pytest.raises(ValueError, match="boş"):
        RAGEvaluator().evaluate_retrieval(retrievers["bm25"], [])


def test_format_comparison_table_escapes_and_handles_empty() -> None:
    report = RAGEvaluator(top_k=1).evaluate_retrieval(
        type("R", (BaseRetriever,), {"search": lambda *a, **k: []})(),
        [example("a.md")],
        "ayar|özel",
    )

    table = format_comparison_table([report])

    assert "ayar\\|özel" in table
    assert len(format_comparison_table([]).splitlines()) == 2
