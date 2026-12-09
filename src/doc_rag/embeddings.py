"""Metinleri L2-normalize vektörlere dönüştüren sağlayıcılar."""

import hashlib
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def normalize_text(text: str) -> str:
    """Eşleştirme için Unicode normalizasyonu ve küçük harfe çevirme.

    "İ".casefold() "i" + birleşik nokta (U+0307) üretir; bu işaret `\\w` sayılmadığı
    için kelimeyi böler. Bu yüzden "İ" önceden "i" yapılır.
    """
    return unicodedata.normalize("NFC", text).replace("İ", "i").casefold()


class BaseEmbedder(ABC):
    """Embedding sağlayıcılarının ortak arayüzü."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Üretilen vektörlerin boyutu."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Her metin için bir vektör döndürür (sıra korunur)."""

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class HashEmbedder(BaseEmbedder):
    """Model gerektirmeyen, kelime sayımına dayalı deterministik embedder.

    Anlamsal benzerlik yakalamaz; test ve offline doğrulama içindir.
    """

    def __init__(self, dimension: int = 128) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension pozitif olmalı: {dimension}")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"\w+", normalize_text(text)):
            # Yerleşik hash() süreçler arasında değişir; SHA-256 değişmez.
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:8], "big") % self.dimension] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # Kelimesiz metin: cosine mesafesi sıfır vektörde tanımsızdır.
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


class SentenceTransformerEmbedder(BaseEmbedder):
    """sentence-transformers ile yerel model; ilk kullanımda yüklenir."""

    def __init__(
        self, model_name: str = "BAAI/bge-m3", device: str | None = None
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: "SentenceTransformer | None" = None

    @property
    def dimension(self) -> int:
        """Modeli yükler."""
        dimension = self._load().get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"Model boyutu belirlenemedi: {self.model_name}")
        return dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def _load(self) -> "SentenceTransformer":
        if self._model is None:
            # İçe aktarma torch'u da yüklediği için burada yapılır.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model
