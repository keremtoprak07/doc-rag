# CLAUDE.md

## Proje Amacı
Kendi dokümanlarımız üzerinden şeffaf, modüler ve ölçülebilir bir RAG boru hattı kurmak.

## Katı Mimari Kurallar
- LangChain, LlamaIndex veya benzeri uçtan uca RAG orkestrasyon kütüphaneleri KULLANMA.
- Her aşama (`ingestion`, `chunking`, `embeddings`, `indexing`, `searching`, `generation`, `evaluation`) `src/doc_rag/` altında bağımsız, tip güvenli (type-hinted) ve birim testli modüller olmalıdır.
- Veri modelleri için `pydantic` v2 kullan.
- Her chunk mutlaka kaynak dosya adını (`source`), sayfa numarasını (`page`, varsa), bölüm başlığını (`section`) ve karakter aralığını (`start_char`, `end_char`) metadata olarak taşımalıdır.
- Paket yönetimi ve komut çalıştırma için `uv` kullan (`uv run pytest`, `uv run python ...`).
- Her faz tamamlandığında ilgili modül için `tests/` altında `pytest` testlerini yaz ve çalıştır.
