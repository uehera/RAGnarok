-- RAGnarok RAES-Oriented Optimized DuckDB Schema Migration (003)
-- Idempotent additive migration: pre-computed chunk metadata, persistent RAES neural caches,
-- DB-backed quarantine forensics, and persistent operational telemetry.

-- 1. Pre-computed chunk & document metadata
ALTER TABLE documents ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS provenance_status TEXT DEFAULT 'UNKNOWN';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS publisher_identity TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS origin_uri TEXT;

ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS token_count INTEGER DEFAULT 0;
ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS normalized_passage_hash TEXT;
ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS content_kind TEXT DEFAULT 'prose';

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS token_count INTEGER DEFAULT 0;
ALTER TABLE processing_jobs ADD COLUMN IF NOT EXISTS duration_ms DOUBLE;

CREATE INDEX IF NOT EXISTS idx_parent_chunks_norm_hash ON parent_chunks(normalized_passage_hash);

-- 2. Pre-ingestion quarantine forensics
CREATE TABLE IF NOT EXISTS quarantine_events (
    quarantine_id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    source_checksum TEXT,
    quarantine_file_path TEXT NOT NULL,
    detected_threats_json JSON NOT NULL,
    max_severity TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUARANTINED'
        CHECK (status IN ('QUARANTINED', 'RELEASED', 'PURGED')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_quarantine_events_status ON quarantine_events(status);

-- 3. Persistent RAES neural feature caches (keyed by content hash + model/revision)
CREATE TABLE IF NOT EXISTS raes_injection_cache (
    cache_key TEXT PRIMARY KEY,
    normalized_passage_hash TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    raw_score DOUBLE NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raes_nli_cache (
    pair_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    entailment DOUBLE NOT NULL,
    contradiction DOUBLE NOT NULL,
    neutral DOUBLE NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. Persistent gateway & operational telemetry
CREATE TABLE IF NOT EXISTS query_executions (
    query_id UUID PRIMARY KEY,
    interface TEXT NOT NULL,
    strategy TEXT NOT NULL,
    rerank_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    multi_hop_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    model_used TEXT,
    fallback_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    terminal_outcome TEXT NOT NULL,
    retrieval_ms DOUBLE,
    rerank_ms DOUBLE,
    raes_context_ms DOUBLE,
    generation_ms DOUBLE,
    total_latency_ms DOUBLE,
    candidates_count INTEGER DEFAULT 0,
    selected_parents_count INTEGER DEFAULT 0,
    withheld BOOLEAN NOT NULL DEFAULT FALSE,
    secrets_redacted_count INTEGER NOT NULL DEFAULT 0,
    gateway_bundle_hash TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE OR REPLACE VIEW v_operational_latency_summary AS
SELECT
    COUNT(*) AS total_requests,
    SUM(CASE WHEN terminal_outcome = 'completed' THEN 1 ELSE 0 END) AS completed_requests,
    SUM(CASE WHEN withheld THEN 1 ELSE 0 END) AS withheld_requests,
    MEDIAN(total_latency_ms) AS total_p50_ms,
    QUANTILE_CONT(total_latency_ms, 0.95) AS total_p95_ms,
    AVG(total_latency_ms) AS total_mean_ms,
    MEDIAN(retrieval_ms) AS retrieval_p50_ms,
    MEDIAN(rerank_ms) AS rerank_p50_ms,
    MEDIAN(raes_context_ms) AS raes_p50_ms,
    MEDIAN(generation_ms) AS generation_p50_ms
FROM query_executions;
