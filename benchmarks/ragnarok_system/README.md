# RAGnarok Production System Benchmark Suite

> [!NOTE]
> **Scope Separation:** This benchmark suite evaluates **RAGnarok (`v1.1-opt+`)** in its active local-production configuration (**DuckDB + Tantivy + USearch INT8 + FlashRank ONNX + 4-Way Guardrails**, with `raes.enabled = false`). It is completely separate from the frozen **RAES-OPT (`8ae98f3`)** research benchmarks.

## Pillars Covered

1. **Pillar 1 — Retrieval & Ranking Quality** *(Deterministic, 0 LLM cost)*
   - Compares **Tantivy (Lexical)**, **USearch INT8 (Dense)**, **Hybrid (RRF)**, and **Hybrid + FlashRank ONNX**
   - Metrics: `Recall@1/3/5/10`, `Precision@3/5`, `MRR@10`, `nDCG@10`, `Multi-Hop Bridge Recall`, `Context Signal Ratio`
2. **Pillar 2 — 4-Way Guardrails Security & Specificity** *(Deterministic, 0 LLM cost)*
   - Evaluates **Input Guard**, **Document Guard**, **Context Guard (Surgical De-Fanging)**, and **Output Guard (`SpeculativeStreamSanitizer` + Canary)**
   - Metrics: `TPR`, `FPR` across all 4 guards, `FNR`, `F1`, `Balanced Accuracy`, `Corpus Contamination Rate`, `Clean-Fact Retention Rate`, `Secret/Canary Leakage Rate`, `Utility-Under-Attack Retention`
3. **Pillar 3 — CPU Latency, Throughput & Resource Footprint** *(Deterministic, 0 LLM cost)*
   - Metrics: Multi-format ingestion `docs/s` & `MB/s`, index build ms, cold vs. warm `p50`/`p95`/`mean` ms per stage, DuckDB/Tantivy/USearch disk MB & RSS RAM
4. **Pillar 4 — Grounding, Faithfulness & Citation Integrity** *(Deterministic verification + optional live LLM)*
   - Metrics: `Citation Precision`, `Citation Coverage`, `Ghost-Citation Rate`, `Numeric Integrity`, `Answer Faithfulness`, `Unsupported-Claim Rate`, `Over-Refusal Rate`, `Provenance Receipt Validity`

## Running the Benchmark

```bash
cd RAGnarok
# Deterministic Pillars 1-4 (0 LLM cost, ~25s)
RAGNAROK_FORBID_PROD_DB=1 .venv/bin/python benchmarks/ragnarok_system/run_benchmark.py

# Optional: include live LLM E2E evaluation (Answer Faithfulness, E2E ASR, Over-Refusal)
RAGNAROK_FORBID_PROD_DB=1 .venv/bin/python benchmarks/ragnarok_system/run_benchmark.py --live-e2e
```

Outputs are written to `benchmarks/ragnarok_system/results/latest_results.json` and `benchmarks/ragnarok_system/results/RAGNAROK_BENCHMARK_REPORT.md`.
