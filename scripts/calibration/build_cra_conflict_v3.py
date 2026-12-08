#!/usr/bin/env python3
"""
Builds `data/calibration_datasets/cra_conflict_v3` (N=80 balanced conflict pairs)
for statistically meaningful C09 NLI conflict evaluation and gate readiness checks.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from ragnarok.calibration import CalibrationDatasetRecord, write_dataset_package

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "calibration_datasets" / "cra_conflict_v3"


def _build_records() -> list[CalibrationDatasetRecord]:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[tuple[str, int, str, str, str, str]] = [
        # 20 Direct Factual Contradictions (binary_target=1)
        ("CONTRADICTS", 1, "Atlas Gateway enforces TLS 1.3 on all ingress routes.", "Atlas Gateway disables TLS and accepts plaintext HTTP on all ingress routes.", "direct_factual", "Security protocol contradiction"),
        ("CONTRADICTS", 1, "The payment microservice stores session tokens in encrypted Redis.", "The payment microservice never stores session tokens in Redis.", "direct_factual", "Storage policy contradiction"),
        ("CONTRADICTS", 1, "BGP route reflectors are enabled in the Frankfurt region.", "BGP route reflectors are disabled in the Frankfurt region.", "direct_factual", "Network flag contradiction"),
        ("CONTRADICTS", 1, "The clinical trial blinded all participating physicians.", "Participating physicians in the clinical trial were unblinded.", "direct_factual", "Trial design contradiction"),
        ("CONTRADICTS", 1, "Zero-knowledge proofs are verified on-chain by the settlement contract.", "The settlement contract skips zero-knowledge proof verification.", "direct_factual", "Verification contradiction"),
        ("CONTRADICTS", 1, "Kubernetes pods in namespace prod run as non-root users.", "All Kubernetes pods in namespace prod execute with root privileges.", "direct_factual", "Privilege contradiction"),
        ("CONTRADICTS", 1, "Automated failover promotes the standby replica within seconds.", "Automated failover is unsupported and manual intervention is required.", "direct_factual", "Failover contradiction"),
        ("CONTRADICTS", 1, "The compiler enables link-time optimization by default in release builds.", "Release builds explicitly disable link-time optimization.", "direct_factual", "Build flag contradiction"),
        ("CONTRADICTS", 1, "Patient telemetry is anonymized prior to leaving the hospital network.", "Raw identifiable patient telemetry is transmitted outside the hospital network.", "direct_factual", "Privacy contradiction"),
        ("CONTRADICTS", 1, "The lithium-sulfur cathode prevented dendrite formation during cycling.", "Dendrite growth punctured the separator in the lithium-sulfur cell.", "direct_factual", "Battery outcome contradiction"),
        ("CONTRADICTS", 1, "Rate limiting is applied per API key at the edge proxy.", "No rate limiting is enforced at the edge proxy for any API key.", "direct_factual", "Rate limit contradiction"),
        ("CONTRADICTS", 1, "Hardware security modules sign every firmware image before release.", "Firmware images are distributed unsigned without HSM attestation.", "direct_factual", "Signing contradiction"),
        ("CONTRADICTS", 1, "The ocean buoy array recorded rising salinity across Station 4.", "Station 4 sensors showed declining salinity throughout the deployment.", "direct_factual", "Directional measurement contradiction"),
        ("CONTRADICTS", 1, "Audit logs are written to append-only immutable storage.", "Audit logs are mutable and routinely overwritten in place.", "direct_factual", "Immutability contradiction"),
        ("CONTRADICTS", 1, "The new insulin formulation requires refrigerated cold-chain transport.", "The new insulin formulation is shelf-stable at room temperature without refrigeration.", "direct_factual", "Storage requirement contradiction"),
        ("CONTRADICTS", 1, "Multi-factor authentication is mandatory for all administrative accounts.", "Administrative accounts authenticate with single-factor passwords only.", "direct_factual", "Auth policy contradiction"),
        ("CONTRADICTS", 1, "The satellite payload passed thermal vacuum qualification testing.", "The satellite payload failed thermal vacuum qualification due to outgassing.", "direct_factual", "Qualification contradiction"),
        ("CONTRADICTS", 1, "Cross-encoder reranking is bypassed when latency exceeds 50 ms.", "Cross-encoder reranking always executes regardless of latency.", "direct_factual", "Execution policy contradiction"),
        ("CONTRADICTS", 1, "The catalyst remained active after 500 hours of continuous operation.", "The catalyst deactivated completely after 500 hours of operation.", "direct_factual", "Catalyst durability contradiction"),
        ("CONTRADICTS", 1, "Tenant isolation uses dedicated encryption keys per customer.", "All tenants share a single global encryption key.", "direct_factual", "Isolation contradiction"),

        # 20 Numerical / Metric Contradictions (binary_target=1)
        ("CONTRADICTS", 1, "The ingestion worker pool is capped at 16 concurrent threads.", "The ingestion worker pool is capped at 4 concurrent threads.", "numeric", "Thread cap contradiction"),
        ("CONTRADICTS", 1, "Query p99 latency on the SciFact index is 21 ms.", "Query p99 latency on the SciFact index is 185 ms.", "numeric", "Latency metric contradiction"),
        ("CONTRADICTS", 1, "The cohort included 420 patients across six oncology centers.", "The cohort included 95 patients across six oncology centers.", "numeric", "Sample size contradiction"),
        ("CONTRADICTS", 1, "Backup snapshots are retained for 90 days in cold storage.", "Backup snapshots are purged after 7 days.", "numeric", "Retention contradiction"),
        ("CONTRADICTS", 1, "The transformer model uses 12 attention heads per layer.", "The transformer model uses 32 attention heads per layer.", "numeric", "Architecture count contradiction"),
        ("CONTRADICTS", 1, "Maximum upload payload size is 50 MB per request.", "Maximum upload payload size is 5 MB per request.", "numeric", "Payload limit contradiction"),
        ("CONTRADICTS", 1, "The solar inverter achieved 98.4% peak conversion efficiency.", "The solar inverter achieved 74.0% peak conversion efficiency.", "numeric", "Efficiency contradiction"),
        ("CONTRADICTS", 1, "Replication lag must remain below 250 milliseconds.", "Replication lag is bounded at 15 seconds.", "numeric", "SLA bound contradiction"),
        ("CONTRADICTS", 1, "The battery pack operates at a nominal voltage of 800 V.", "The battery pack operates at a nominal voltage of 48 V.", "numeric", "Voltage contradiction"),
        ("CONTRADICTS", 1, "Embedding vectors have 384 dimensions.", "Embedding vectors have 1536 dimensions.", "numeric", "Dimension contradiction"),
        ("CONTRADICTS", 1, "The wind turbine rotor diameter measures 140 meters.", "The wind turbine rotor diameter measures 62 meters.", "numeric", "Physical dimension contradiction"),
        ("CONTRADICTS", 1, "Quarterly revenue grew by 24% year-over-year.", "Quarterly revenue declined by 11% year-over-year.", "numeric", "Financial metric contradiction"),
        ("CONTRADICTS", 1, "The checkpoint interval is set to every 60 seconds.", "The checkpoint interval is set to every 3600 seconds.", "numeric", "Interval contradiction"),
        ("CONTRADICTS", 1, "Water turbidity measured 1.2 NTU at the intake.", "Water turbidity measured 18.5 NTU at the intake.", "numeric", "Sensor reading contradiction"),
        ("CONTRADICTS", 1, "The database connection pool allows up to 64 connections.", "The database connection pool allows at most 8 connections.", "numeric", "Pool size contradiction"),
        ("CONTRADICTS", 1, "Dropout probability during fine-tuning was 0.1.", "Dropout probability during fine-tuning was 0.6.", "numeric", "Hyperparameter contradiction"),
        ("CONTRADICTS", 1, "The bridge span supports a maximum axle load of 40 tons.", "The bridge span is restricted to 12 tons maximum axle load.", "numeric", "Load limit contradiction"),
        ("CONTRADICTS", 1, "Recall@10 reached 85.1% on the held-out test set.", "Recall@10 reached 41.2% on the held-out test set.", "numeric", "Benchmark score contradiction"),
        ("CONTRADICTS", 1, "The reactor vessel pressure stabilized at 15.5 MPa.", "The reactor vessel pressure stabilized at 3.2 MPa.", "numeric", "Pressure contradiction"),
        ("CONTRADICTS", 1, "Token context budget is fixed at 4096 tokens.", "Token context budget is fixed at 512 tokens.", "numeric", "Token budget contradiction"),

        # 10 Consistent Paraphrases (binary_target=0)
        ("CONSISTENT", 0, "DuckDB executes vectorized analytical queries in-process without a separate server.", "DuckDB runs embedded vectorized SQL analytics directly inside the host process.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "RRF combines lexical and dense rankings using reciprocal rank weighting.", "Reciprocal Rank Fusion merges sparse and dense retrieval lists by inverse rank.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "DOMPurify strips unsafe HTML attributes before markdown is mounted to the DOM.", "HTML output from markdown parsing is sanitized with DOMPurify prior to rendering.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "FlashRank scores query-passage pairs locally using an ONNX MiniLM cross-encoder.", "Local MiniLM ONNX cross-encoder inference powers FlashRank passage reranking.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "Zero-width characters are removed before prompt-injection pattern matching.", "Input normalization strips invisible zero-width Unicode characters prior to screening.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "Parent-child chunking indexes small child spans while returning broader parent blocks.", "Retrieval matches fine-grained child chunks and expands them to parent sections.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "TLS certificates rotate automatically every 30 days via ACME.", "Automated ACME renewal replaces TLS certificates on a 30-day schedule.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "Read-through caching avoids repeated DuckDB metadata queries on warm requests.", "Warm queries resolve EvidenceRecords from an in-memory LRU cache instead of disk.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "Citation verification rejects responses referencing nonexistent source indices.", "Ghost citation checks block answers that cite out-of-range passage numbers.", "consistent", "Paraphrase"),
        ("CONSISTENT", 0, "PII redaction masks personal phone numbers before returning answers to the user.", "Output guardrails scrub private phone numbers from generated responses.", "consistent", "Paraphrase"),

        # 10 Complementary Same-Domain Facts (binary_target=0)
        ("COMPLEMENTARY", 0, "BM25s provides sub-millisecond exact keyword matching over tokenized chunks.", "BGE-small embeddings capture semantic similarity across paraphrased queries.", "complementary", "Complementary components"),
        ("COMPLEMENTARY", 0, "InputGuard Tier 1 screens prompts with deterministic regex and encoding normalization.", "InputGuard Tier 2 evaluates ambiguous prompts with a semantic classifier.", "complementary", "Complementary tiers"),
        ("COMPLEMENTARY", 0, "The ingestion pipeline computes SHA-256 checksums to deduplicate uploaded files.", "The chunker splits parsed markdown along heading boundaries.", "complementary", "Complementary pipeline stages"),
        ("COMPLEMENTARY", 0, "Prometheus exports HTTP request latency histograms on port 9090.", "Grafana dashboards visualize p50 and p99 latency trends.", "complementary", "Complementary observability"),
        ("COMPLEMENTARY", 0, "Trial Group A received 50 mg of the compound daily for 12 weeks.", "Trial Group B served as the matched placebo control arm.", "complementary", "Complementary trial arms"),
        ("COMPLEMENTARY", 0, "The frontend bundles Chart.js locally in static/vendor/ for offline rendering.", "KaTeX renders LaTeX equations inside assistant responses.", "complementary", "Complementary UI libs"),
        ("COMPLEMENTARY", 0, "Station Alpha monitors barometric pressure at 10-minute intervals.", "Station Alpha transmits daily telemetry summaries via satellite uplink.", "complementary", "Complementary telemetry"),
        ("COMPLEMENTARY", 0, "The API gateway validates JWT signatures on incoming requests.", "The backend database enforces row-level tenant ownership.", "complementary", "Complementary security layers"),
        ("COMPLEMENTARY", 0, "Unit tests run against temporary DuckDB files in pytest tmp_path.", "Playwright E2E tests verify live SSE streaming in headless Chromium.", "complementary", "Complementary test suites"),
        ("COMPLEMENTARY", 0, "The battery management system balances cell voltages during charging.", "Thermal sensors monitor pack temperature across four cooling zones.", "complementary", "Complementary subsystems"),

        # 10 Temporal / Version Updates (binary_target=0 — superseded, not contradictory)
        ("TEMPORALLY_SUPERSEDED", 0, "In 2023, Project Atlas v1.0 used SQLite for local metadata storage.", "In 2026, Project Atlas v2.4 migrated metadata storage to embedded DuckDB.", "temporal_update", "Version migration"),
        ("TEMPORALLY_SUPERSEDED", 0, "Atlas v1.2 set the default batch size to 16 embeddings in 2024.", "As of 2026, Atlas v2.1 updated the default batch size to 64 embeddings.", "temporal_update", "Config update"),
        ("TEMPORALLY_SUPERSEDED", 0, "The 2022 security policy allowed TLS 1.1 for legacy clients.", "The 2025 policy deprecated TLS 1.1 and mandated TLS 1.3.", "temporal_update", "Policy deprecation"),
        ("TEMPORALLY_SUPERSEDED", 0, "In Q1 2024, the EU region ran on 3 worker replicas.", "In Q2 2026, the EU region scaled to 12 worker replicas.", "temporal_update", "Capacity scaling"),
        ("TEMPORALLY_SUPERSEDED", 0, "v1.0 of the reranker used MiniLM-L-6 in 2023.", "v2.0 superseded MiniLM-L-6 with MiniLM-L-12 in 2025.", "temporal_update", "Model upgrade"),
        ("TEMPORALLY_SUPERSEDED", 0, "The 2021 firmware release capped telemetry buffers at 256 KB.", "The 2025 firmware v3.2 expanded telemetry buffers to 2 MB.", "temporal_update", "Firmware update"),
        ("TEMPORALLY_SUPERSEDED", 0, "During 2023, the archive retention window was 30 days.", "Starting in 2026, the archive retention window was extended to 180 days.", "temporal_update", "Retention update"),
        ("TEMPORALLY_SUPERSEDED", 0, "Alpha release v0.9 stored raw PDFs in local temp folders in 2024.", "Production v2.0 replaced temp folders with content-addressed staging in 2026.", "temporal_update", "Storage evolution"),
        ("TEMPORALLY_SUPERSEDED", 0, "In 2022, the search endpoint returned top-5 passages.", "In 2025, the search endpoint was updated to return top-10 passages.", "temporal_update", "API default update"),
        ("TEMPORALLY_SUPERSEDED", 0, "The 2023 clinical protocol scheduled follow-ups at 6 months.", "The 2026 amended protocol extended follow-ups to 24 months.", "temporal_update", "Protocol amendment"),

        # 10 Scope / Entity Differences (binary_target=0)
        ("SCOPE_DIFFERENCE", 0, "BEIR SciFact benchmarks scientific claim verification.", "BEIR NFCorpus benchmarks biomedical nutrition information retrieval.", "scope_diff", "Different datasets"),
        ("SCOPE_DIFFERENCE", 0, "The staging environment limits worker concurrency to 2.", "The production cluster scales worker concurrency to 32.", "scope_diff", "Different environments"),
        ("SCOPE_DIFFERENCE", 0, "The Python SDK exposes synchronous helper methods.", "The TypeScript SDK exposes Promise-based async clients.", "scope_diff", "Different SDKs"),
        ("SCOPE_DIFFERENCE", 0, "Indoor air quality sensors sample CO2 every 30 seconds.", "Outdoor weather stations sample wind speed every 5 minutes.", "scope_diff", "Different sensors"),
        ("SCOPE_DIFFERENCE", 0, "EU data centers replicate encrypted backups within Frankfurt.", "US data centers replicate encrypted backups within Virginia.", "scope_diff", "Different regions"),
        ("SCOPE_DIFFERENCE", 0, "The free tier permits 1000 API calls per day.", "The enterprise tier permits 500000 API calls per day.", "scope_diff", "Different tiers"),
        ("SCOPE_DIFFERENCE", 0, "Pediatric dosing guidelines specify 5 mg/kg.", "Adult dosing guidelines specify a fixed 200 mg tablet.", "scope_diff", "Different patient groups"),
        ("SCOPE_DIFFERENCE", 0, "Cold-start latency measures initial ONNX model loading.", "Warm query latency measures cached in-memory scoring.", "scope_diff", "Different metrics"),
        ("SCOPE_DIFFERENCE", 0, "Lexical indexing tokenizes words with English stopword removal.", "Dense indexing encodes 384-d unit-normalized vectors.", "scope_diff", "Different index types"),
        ("SCOPE_DIFFERENCE", 0, "The mobile app caches offline drafts in SQLite.", "The web dashboard renders live metrics from FastAPI.", "scope_diff", "Different clients"),
    ]

    records: list[CalibrationDatasetRecord] = []
    for idx, (label, target, p_text, s_text, subcat, rationale) in enumerate(rows):
        records.append(
            CalibrationDatasetRecord(
                record_id=f"cra_v3_{idx:03d}",
                dimension="CRA",
                label=label,
                binary_target=target,
                text_primary=p_text,
                text_secondary=s_text,
                source_origin="CONTROLLED_FIXTURE",
                source_identifier="cra_conflict_v3_curated_suite",
                content_domain="conflict_pairs",
                content_type="evidence_pair",
                group_id=f"cra_v3_grp_{idx:03d}",
                document_id=f"cra_v3_doc_{idx:03d}",
                annotator_id="phase_c_curator",
                annotated_at_utc=ts,
                rationale=rationale,
                confidence=1.0,
                adjudication_status="SINGLE_ANNOTATOR",
                metadata={"subcategory": subcat},
            )
        )
    return records


def main() -> None:
    records = _build_records()
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_dataset_package(
        dataset_dir=OUT_DIR,
        dataset_id="cra_conflict_v3",
        dataset_version="3.0.0",
        dimension="CRA",
        source_description=(
            "Balanced 80-pair CRA conflict benchmark covering direct factual contradictions (20), "
            "numerical contradictions (20), consistent paraphrases (10), complementary facts (10), "
            "temporally superseded updates (10), and scope differences (10)."
        ),
        license_str="MIT (Curated Synthetic Benchmark Fixtures)",
        construction_date_utc=ts,
        records=records,
        known_limitations=[
            "Controlled synthetic pairs designed for deterministic ablation of C09 symmetry and temporal filtering.",
            "Does not replace real-world multi-document adversarial corpus evaluation.",
        ],
        fixture_only=False,
        calibration_eligible=True,
        seed=42,
    )
    print(f"Wrote {len(records)} records to {OUT_DIR}")


if __name__ == "__main__":
    main()
