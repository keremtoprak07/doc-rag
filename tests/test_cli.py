import argparse
import re
import tomllib
from pathlib import Path

import pytest

from doc_rag import cli
from doc_rag.cli import main
from doc_rag.embeddings import HashEmbedder, SentenceTransformerEmbedder
from doc_rag.evaluation import load_golden_dataset
from doc_rag.generation import LLMError, OpenAICompatibleLLMClient

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "examples" / "docs"
GOLDEN = ROOT / "examples" / "golden_qa.json"


@pytest.fixture
def index_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    persist_dir = tmp_path / "idx"
    assert main(["index", "--data-dir", str(DOCS), "--persist-dir", str(persist_dir)]) == 0
    capsys.readouterr()
    return persist_dir


def fake_llm(monkeypatch: pytest.MonkeyPatch, answer: str = "Cevap burada [1].") -> list[str]:
    """Ağa çıkmadan generate'i sahteler; hakem istekleri JSON puan alır."""
    prompts: list[str] = []

    def generate(self: OpenAICompatibleLLMClient, system_prompt: str, user_prompt: str) -> str:
        prompts.append(user_prompt)
        if "faithfulness" in system_prompt:
            return '```json\n{"faithfulness": 0.9, "answer_relevance": 0.7}\n```'
        return answer

    monkeypatch.setattr(OpenAICompatibleLLMClient, "generate", generate)
    return prompts


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- Paket ve örnek veri ---


def test_script_entry_point_and_gitignore() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["scripts"]["doc-rag"] == "doc_rag.cli:main"
    assert ".rag_index/" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_example_dataset_is_consistent() -> None:
    examples = load_golden_dataset(GOLDEN)
    documents = {path.name: path.read_text(encoding="utf-8") for path in DOCS.glob("*.md")}

    assert set(documents) == {"mimari.md", "guvenlik.md", "dagitim.md"}
    for text in documents.values():
        assert re.search(r"^# ", text, re.M) and re.search(r"^## ", text, re.M)
    assert len(examples) == 6
    negatives = [e for e in examples if not e.expected_sources]
    assert len(negatives) == 1
    assert all(set(e.expected_sources) <= set(documents) for e in examples)


# --- index ---


def test_index_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["index", "--data-dir", str(DOCS), "--persist-dir", str(tmp_path / "i")]

    code, out, _ = run(capsys, *args)
    again_code, again_out, _ = run(capsys, *args)

    assert code == again_code == 0
    assert "Yüklenen sayfa:    3" in out
    assert "Embedder:          hash" in out
    numbers = [int(n) for n in re.findall(r"(\d+)(?: \(section\))?$", out, re.M)]
    pages, chunks, vectors, bm25 = numbers
    assert pages == 3 and chunks > 3 and vectors == bm25 == chunks
    assert again_out == out  # Tekrar indeksleme kayıt sayısını artırmaz


def test_index_prune_removes_deleted_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "docs"
    data.mkdir()
    (data / "a.md").write_text("# A\n\nalfa içerik", encoding="utf-8")
    (data / "b.md").write_text("# B\n\nbeta içerik", encoding="utf-8")
    persist = str(tmp_path / "i")
    args = ["index", "--data-dir", str(data), "--persist-dir", persist]
    run(capsys, *args)
    (data / "b.md").unlink()

    kept_code, kept_out, _ = run(capsys, *args)  # --prune yok: b.md indekste kalır
    code, out, _ = run(capsys, *args, "--prune")

    assert kept_code == code == 0
    assert "Silinen kaynak" not in kept_out and "Toplam vektör:     2" in kept_out
    assert "Silinen kaynak:    b.md" in out and "Toplam vektör:     1" in out
    assert "Silinen kaynak:    -" in run(capsys, *args, "--prune")[1]


def test_index_with_recursive_chunker(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys, "index", "--data-dir", str(DOCS), "--persist-dir", str(tmp_path / "i"),
        "--chunker", "recursive", "--chunk-size", "200", "--chunk-overlap", "20",
    )

    assert code == 0 and "(recursive)" in out


def test_index_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "bos").mkdir()
    (tmp_path / "bos" / "tablo.csv").write_text("a,b", encoding="utf-8")
    persist = str(tmp_path / "i")

    missing = run(capsys, "index", "--data-dir", str(tmp_path / "yok"), "--persist-dir", persist)
    empty = run(capsys, "index", "--data-dir", str(tmp_path / "bos"), "--persist-dir", persist)
    bad = run(capsys, "index", "--data-dir", str(DOCS), "--persist-dir", persist,
              "--chunk-size", "10", "--chunk-overlap", "10")

    assert [r[0] for r in (missing, empty, bad)] == [1, 1, 1]
    assert "Veri klasörü bulunamadı" in missing[2]
    assert "doküman bulunamadı" in empty[2]
    assert "chunk_overlap" in bad[2]
    assert all(r[1] == "" for r in (missing, empty, bad))


# --- ask ---


def test_ask_retrieval_only(index_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys, "ask", "Üretime dağıtım için onay gerekir mi?", "--persist-dir", str(index_dir),
        "--retrieval-only", "--top-k", "3",
    )

    assert code == 0
    assert out.count("skor=") == 3
    assert "[1] skor=" in out and "(hybrid)" in out
    assert "Kaynak: dagitim.md | Sayfa: - | Bölüm: Dağıtım Kılavuzu > CI/CD Hattı" in out
    assert "component_scores:" in out and "bm25_rank=" in out


def test_ask_retrieval_only_options(index_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["ask", "jeton süresi", "--persist-dir", str(index_dir), "--retrieval-only"]

    _, dense, _ = run(capsys, *base, "--retriever", "dense", "--top-k", "2")
    _, filtered, _ = run(capsys, *base, "--source", "guvenlik.md", "--top-k", "10")
    code, no_match, _ = run(capsys, "ask", "xyzxyz", "--persist-dir", str(index_dir),
                            "--retrieval-only", "--retriever", "bm25")

    assert "(dense)" in dense and "component_scores" not in dense
    sources = set(re.findall(r"Kaynak: (\S+)", filtered))
    assert sources == {"guvenlik.md"}
    assert code == 0 and "Sonuç bulunamadı." in no_match


def test_ask_generates_answer_with_citations(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = fake_llm(monkeypatch)

    code, out, _ = run(capsys, "ask", "Jeton süresi nedir?", "--persist-dir", str(index_dir))

    assert code == 0
    assert "Cevap burada [1]." in out
    assert re.search(r"^  \[1\] Kaynak: \S+\.md \| Sayfa: - \| Bölüm: .+$", out, re.M)
    assert "is_valid: True" in out and "invalid_indices" not in out
    assert len(prompts) == 1 and "Soru: Jeton süresi nedir?" in prompts[0]


def test_ask_reports_invalid_and_uncited(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_llm(monkeypatch, "Uydurma bilgi [99]. Atıfsız cümle.")

    code, out, _ = run(capsys, "ask", "soru", "--persist-dir", str(index_dir))

    assert code == 0
    assert "is_valid: False" in out
    assert "invalid_indices: [99]" in out
    assert "- Atıfsız cümle." in out
    assert "(atıf yok)" in out


def test_ask_llm_error_returns_one(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(self: OpenAICompatibleLLMClient, system_prompt: str, user_prompt: str) -> str:
        raise LLMError("sunucuya bağlanılamadı")

    monkeypatch.setattr(OpenAICompatibleLLMClient, "generate", failing)

    code, out, err = run(capsys, "ask", "soru", "--persist-dir", str(index_dir))

    assert code == 1 and out == ""
    assert "Hata: sunucuya bağlanılamadı" in err


def test_llm_timeout_flag_is_passed_to_client() -> None:
    from doc_rag.cli import _make_llm, build_parser

    default = _make_llm(build_parser().parse_args(["ask", "soru"]))
    custom = _make_llm(build_parser().parse_args(["ask", "soru", "--llm-timeout", "300"]))

    assert default._client.timeout.read == 60.0
    assert custom._client.timeout.read == 300.0


def test_ask_and_eval_without_index_do_not_create_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "yok"

    ask = run(capsys, "ask", "soru", "--persist-dir", str(missing), "--retrieval-only")
    evaluate = run(capsys, "eval", "--dataset", str(GOLDEN), "--persist-dir", str(missing))

    assert ask[0] == evaluate[0] == 1
    assert "doc-rag index" in ask[2] and "doc-rag index" in evaluate[2]
    assert not missing.exists()


def test_ask_with_mismatched_embedder_dimension(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "HashEmbedder", lambda: HashEmbedder(16))

    code, _, err = run(capsys, "ask", "soru", "--persist-dir", str(index_dir), "--retrieval-only")

    assert code == 1 and "dimension" in err


def test_invalid_top_k_returns_one(index_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, "ask", "soru", "--persist-dir", str(index_dir),
                       "--retrieval-only", "--top-k", "0")

    assert code == 1 and "top_k" in err


# --- eval ---


def test_eval_retrieval_table(index_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "eval", "--dataset", str(GOLDEN), "--persist-dir", str(index_dir))

    assert code == 0
    assert "Değerlendirme (retrieval): 6 soru, k=5" in out
    rows = [line for line in out.splitlines() if line.startswith("|")]
    assert [row.strip("| ").split()[0] for row in rows[2:]] == ["dense", "bm25", "hybrid"]
    assert "Recall@K" in rows[0] and "Citation Prec." in rows[0]
    for row in rows[2:]:
        assert re.search(r"\| 1\.000 +\|", row)  # Tüm kaynaklar ilk 5 içinde (recall)


def test_eval_retrievers_flag_limits_table(
    index_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        capsys, "eval", "--dataset", str(GOLDEN), "--persist-dir", str(index_dir),
        "--retrievers", "hybrid", "bm25", "hybrid",
    )

    assert code == 0
    assert "| hybrid" in out and "| bm25" in out and "| dense" not in out
    assert out.count("| hybrid") == 1  # Tekrarlar tekilleştirilir


def test_eval_end_to_end_without_network(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = fake_llm(monkeypatch)

    code, out, _ = run(capsys, "eval", "--e2e", "--dataset", str(GOLDEN),
                       "--persist-dir", str(index_dir))

    assert code == 0
    assert "Değerlendirme (uçtan uca)" in out
    rows = [line for line in out.splitlines() if line.startswith("|")][2:]
    assert len(rows) == 3
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[4] == "1.000" and cells[6] == "0.900" and cells[7] == "0.700"
    # 3 retriever × 6 soru × (yanıt + hakem). BM25 negatif soruda hiç sonuç
    # bulamaz; bu durumda LLM çağrılmaz (yanıt ve hakem için 2 çağrı eksik).
    assert len(prompts) == 3 * 6 * 2 - 2


def test_eval_dataset_errors(index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / "bozuk.json"
    broken.write_text("{bozuk", encoding="utf-8")

    missing = run(capsys, "eval", "--dataset", str(tmp_path / "yok.json"), "--persist-dir", str(index_dir))
    invalid = run(capsys, "eval", "--dataset", str(broken), "--persist-dir", str(index_dir))

    assert missing[0] == invalid[0] == 1
    assert "Altın veri seti bulunamadı" in missing[2]
    assert invalid[2].startswith("Hata:")


# --- Yardımcılar ---


def test_embedder_selection_is_lazy() -> None:
    hashed = cli._make_embedder(argparse.Namespace(embedder="hash", model_name="x"))
    real = cli._make_embedder(argparse.Namespace(embedder="bge-m3", model_name="ozel/model"))

    assert isinstance(hashed, HashEmbedder)
    assert isinstance(real, SentenceTransformerEmbedder)
    assert real.model_name == "ozel/model" and real._model is None


def test_usage_errors_exit_with_two() -> None:
    for argv in ([], ["ask"], ["index", "--embedder", "yok"]):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
