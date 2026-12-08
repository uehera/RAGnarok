# Project Atlas — Q4 Retrieval Migration Notes

Following the v1.0 specification authored by **Dr. Elena Vance**, the Atlas retrieval team migrated from standalone keyword search to **Dual-Engine Hybrid Retrieval**:

- **Dense Index:** TurboVec 384-d cosine similarity (`BAAI/bge-small-en-v1.5`).
- **Lexical Index:** BM25s inverted index fused via Reciprocal Rank Fusion (`k=60`).
- **Gateway Policy (`Atlas-Gateway-Rule-42`):** Every assembled context bundle must carry a verified `UniversalGenerationGateway` SHA-256 snapshot hash before LLM synthesis.
