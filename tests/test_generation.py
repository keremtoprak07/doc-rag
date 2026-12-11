import json

import httpx
import pytest

from doc_rag.generation import (
    INSUFFICIENT_EVIDENCE_TEXT,
    BaseLLMClient,
    LLMError,
    OpenAICompatibleLLMClient,
    RAGGenerator,
    build_grounded_prompts,
    extract_citation_indices,
    format_context_blocks,
    verify_citations,
)
from doc_rag.schemas import Chunk, ChunkMetadata, SearchResult
from doc_rag.searching import BaseRetriever


def make_result(
    rank: int, page: int | None = None, section: str | None = None
) -> SearchResult:
    text = f"Kaynak metni {rank}"
    return SearchResult(
        chunk=Chunk(
            chunk_id=f"id-{rank}",
            text=text,
            metadata=ChunkMetadata(
                source=f"dosya{rank}.md",
                page=page,
                section=section,
                start_char=0,
                end_char=len(text),
                chunk_index=0,
            ),
        ),
        score=1.0 / rank,
        rank=rank,
        retriever="hybrid",
    )


RESULTS = [make_result(1, page=3, section="Giriş > Kurulum"), make_result(2)]


class FakeLLMClient(BaseLLMClient):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


class FakeRetriever(BaseRetriever):
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, int, str | None]] = []

    def search(
        self, query: str, top_k: int = 5, source_filter: str | None = None
    ) -> list[SearchResult]:
        self.calls.append((query, top_k, source_filter))
        return self.results


def generate(reply: str, results: list[SearchResult] = RESULTS):
    llm = FakeLLMClient(reply)
    return RAGGenerator(FakeRetriever(results), llm).answer("soru?"), llm


# --- RAGGenerator ---


def test_valid_citations_become_citation_objects() -> None:
    result, llm = generate("Kurulum şöyle yapılır [1]. Ayrıca bunu da bilmelisin [2].")

    assert [c.model_dump() for c in result.citations] == [
        {"index": 1, "chunk_id": "id-1", "source": "dosya1.md", "page": 3,
         "section": "Giriş > Kurulum"},
        {"index": 2, "chunk_id": "id-2", "source": "dosya2.md", "page": None,
         "section": None},
    ]
    assert result.verification.is_valid is True
    assert result.verification.used_indices == [1, 2]
    assert result.verification.has_sufficient_evidence is True
    assert result.retrieved_chunks == RESULTS
    assert result.query == "soru?"
    assert len(llm.calls) == 1


def test_only_cited_sources_are_listed_once() -> None:
    result, _ = generate("  Bilgi [2]. Yine aynı bilgi [2, 2].\n")

    assert [c.index for c in result.citations] == [2]
    assert result.answer == "Bilgi [2]. Yine aynı bilgi [2, 2]."


@pytest.mark.parametrize("reply, invalid", [
    ("Doğru [1]. Uydurma [99].", [99]),
    ("Sıfırıncı kaynak [0].", [0]),
    ("Karışık [1, 5] ve [0].", [5, 0]),
])
def test_invalid_indices_are_detected(reply: str, invalid: list[int]) -> None:
    result, _ = generate(reply)

    assert result.verification.invalid_indices == invalid
    assert result.verification.is_valid is False
    assert all(1 <= c.index <= len(RESULTS) for c in result.citations)


def test_uncited_sentences_are_detected() -> None:
    result, _ = generate("Birinci olgu [1]. İkinci olgu atıfsız. Üçüncü olgu [2]!")

    assert result.verification.uncited_sentences == ["İkinci olgu atıfsız."]
    assert result.verification.is_valid is False
    assert result.verification.invalid_indices == []


def test_answer_without_any_citation_is_invalid() -> None:
    result, _ = generate("Tamamen atıfsız bir yanıt.")

    assert result.verification.used_indices == []
    assert result.verification.uncited_sentences == ["Tamamen atıfsız bir yanıt."]
    assert result.verification.is_valid is False


def test_insufficient_evidence_answer() -> None:
    result, llm = generate(INSUFFICIENT_EVIDENCE_TEXT)

    verification = result.verification
    assert verification.has_sufficient_evidence is False
    assert verification.is_valid is True
    assert verification.uncited_sentences == []
    assert result.citations == []
    assert len(llm.calls) == 1


def test_no_retrieval_results_skips_llm() -> None:
    llm = FakeLLMClient("çağrılmamalı")
    retriever = FakeRetriever([])

    result = RAGGenerator(retriever, llm, top_k=4).answer(
        "soru?", source_filter="a.md"
    )

    assert llm.calls == []
    assert retriever.calls == [("soru?", 4, "a.md")]
    assert result.answer == INSUFFICIENT_EVIDENCE_TEXT
    assert result.citations == [] and result.retrieved_chunks == []
    assert result.verification.has_sufficient_evidence is False
    assert result.verification.is_valid is True


def test_top_k_override_and_prompts_reach_llm() -> None:
    retriever, llm = FakeRetriever(RESULTS), FakeLLMClient("Bilgi [1].")

    RAGGenerator(retriever, llm, top_k=5).answer("Nasıl kurulur?", top_k=2)

    assert retriever.calls == [("Nasıl kurulur?", 2, None)]
    system_prompt, user_prompt = llm.calls[0]
    assert (system_prompt, user_prompt) == build_grounded_prompts("Nasıl kurulur?", RESULTS)


# --- Prompt ve bağlam ---


def test_format_context_blocks() -> None:
    assert format_context_blocks(RESULTS) == (
        "[1] Kaynak: dosya1.md | Sayfa: 3 | Bölüm: Giriş > Kurulum\n"
        "Kaynak metni 1\n\n"
        "[2] Kaynak: dosya2.md | Sayfa: - | Bölüm: -\n"
        "Kaynak metni 2"
    )


def test_grounded_prompts_content() -> None:
    system_prompt, user_prompt = build_grounded_prompts("Soru metni?", RESULTS)

    assert INSUFFICIENT_EVIDENCE_TEXT in system_prompt
    assert "[1]" in system_prompt and "uydurma" in system_prompt
    assert format_context_blocks(RESULTS) in user_prompt
    assert user_prompt.endswith("Soru: Soru metni?")


# --- Atıf çıkarımı ve doğrulama ---


@pytest.mark.parametrize("text, expected", [
    ("a [1] b [2] c [1]", [1, 2]),
    ("a [2, 1] b [3,4]", [2, 1, 3, 4]),
    ("liste [x] [] [1a] [1.5] [-1]", []),
    ("kod `a[1]` ve ```\nb[2]\n``` sonra [3]", [3]),
    ("bağlantı [1](http://x) ve atıf [2]", [2]),
    ("büyük [007] [0]", [7, 0]),
    ("", []),
])
def test_extract_citation_indices(text: str, expected: list[int]) -> None:
    assert extract_citation_indices(text) == expected


@pytest.mark.parametrize("answer", [
    "Olgu bir. [1] Olgu iki. [2]",
    "- Madde bir [1]\n- Madde iki [2]\n",
    "Tek cümle [1, 2].",
    "Pi 3.14 değeridir [1]. Sonuç [2].",
])
def test_citation_placement_styles_are_valid(answer: str) -> None:
    verification = verify_citations(answer, RESULTS)

    assert verification.uncited_sentences == []
    assert verification.is_valid is True


def test_uncited_sentences_in_lists_and_whitespace_insensitive_insufficient() -> None:
    verification = verify_citations("- Atıflı [1]\n- Atıfsız madde\n---\n", RESULTS)
    assert verification.uncited_sentences == ["Atıfsız madde"]

    spaced = INSUFFICIENT_EVIDENCE_TEXT.replace(" ", "\n  ")
    assert verify_citations(spaced, RESULTS).has_sufficient_evidence is False


def test_insufficient_text_with_invalid_citation_is_still_invalid() -> None:
    verification = verify_citations(f"{INSUFFICIENT_EVIDENCE_TEXT} [9]", RESULTS)

    assert verification.has_sufficient_evidence is False
    assert verification.invalid_indices == [9]
    assert verification.is_valid is False


# --- OpenAICompatibleLLMClient (ağ olmadan) ---


def make_client(handler, **kwargs) -> OpenAICompatibleLLMClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleLLMClient("model-x", http_client=http_client, **kwargs)


def test_client_request_and_response() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Yanıt [1]"}}]})

    client = make_client(handler, base_url="http://yerel:1234/v1/", api_key="anahtar")

    assert client.generate("sistem", "kullanıcı") == "Yanıt [1]"
    [request] = seen
    assert str(request.url) == "http://yerel:1234/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer anahtar"
    assert json.loads(request.content) == {
        "model": "model-x",
        "temperature": 0.0,
        "stream": False,
        "messages": [
            {"role": "system", "content": "sistem"},
            {"role": "user", "content": "kullanıcı"},
        ],
    }


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/model-x:generateContent"
VERTEX_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models/model-x:generateContent"
GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "Gemini yanıtı [1]"}]}}]}


def test_aq_api_key_routes_to_vertex_gemini() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=GEMINI_OK)

    client = make_client(handler, api_key="AQ.gizli", temperature=0.2)

    assert client.generate("sistem", "kullanıcı") == "Gemini yanıtı [1]"
    [request] = seen
    assert str(request.url) == VERTEX_URL
    assert request.headers["x-goog-api-key"] == "AQ.gizli"
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "systemInstruction": {"parts": [{"text": "sistem"}]},
        "contents": [{"role": "user", "parts": [{"text": "kullanıcı"}]}],
        "generationConfig": {"temperature": 0.2},
    }


def test_generativelanguage_host_without_aq_key_keeps_v1beta() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=GEMINI_OK)

    client = make_client(
        handler,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="baska-anahtar",
    )

    assert client.generate("s", "u") == "Gemini yanıtı [1]"
    assert str(seen[0].url) == GEMINI_URL
    assert seen[0].headers["x-goog-api-key"] == "baska-anahtar"


def test_aiplatform_base_url_routes_to_vertex() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=GEMINI_OK)

    client = make_client(
        handler, base_url="https://aiplatform.googleapis.com/v1", api_key="baska-anahtar"
    )

    assert client.generate("s", "u") == "Gemini yanıtı [1]"
    assert str(seen[0].url) == VERTEX_URL
    assert seen[0].headers["x-goog-api-key"] == "baska-anahtar"


def test_aq_key_wins_over_generativelanguage_host() -> None:
    client = make_client(
        lambda request: httpx.Response(200),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="AQ.x",
    )

    assert client.url == VERTEX_URL


@pytest.mark.parametrize("response", [
    httpx.Response(403, text="yasak"),
    httpx.Response(200, text="json değil"),
    httpx.Response(200, json={"candidates": []}),
    httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": None}]}}]}),
])
def test_gemini_errors_raise_llm_error(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        make_client(lambda request: response, api_key="AQ.x").generate("s", "u")


def test_non_google_client_keeps_openai_behavior() -> None:
    client = make_client(lambda request: httpx.Response(200), api_key="sk-abc")

    assert client.use_gemini_native is False
    assert client.url.endswith("/chat/completions")


@pytest.mark.parametrize("response", [
    httpx.Response(500, text="hata"),
    httpx.Response(200, text="json değil"),
    httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
])
def test_client_errors_raise_llm_error(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        make_client(lambda request: response).generate("s", "u")


def test_client_connection_error_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("bağlanılamadı")

    with pytest.raises(LLMError, match="bağlanılamadı"):
        make_client(handler).generate("s", "u")
