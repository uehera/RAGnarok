-- RAGnarok RAES Evidence Registry Migration (002)
-- Additive schema preserving documents, parent_chunks, chunks, and processing_jobs.

CREATE TABLE IF NOT EXISTS evidence_records (
    evidence_id UUID PRIMARY KEY,
    document_id UUID NOT NULL,
    parent_chunk_id UUID,
    chunk_id UUID,
    content_version INTEGER NOT NULL DEFAULT 1,
    source_file_hash TEXT NOT NULL,
    normalized_passage_hash TEXT NOT NULL,
    publisher_identity TEXT,
    origin_uri TEXT,
    provenance_status TEXT NOT NULL DEFAULT 'UNKNOWN'
        CHECK (provenance_status IN ('VERIFIED', 'UNVERIFIED', 'UNKNOWN', 'QUARANTINED')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evidence_instances (
    instance_id UUID PRIMARY KEY,
    query_id UUID NOT NULL,
    evidence_id UUID NOT NULL,
    content_version INTEGER NOT NULL,
    normalized_passage_hash TEXT NOT NULL,
    retrieval_rank INTEGER,
    retrieval_scores_json JSON,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evidence_assessments (
    assessment_id UUID PRIMARY KEY,
    instance_id UUID NOT NULL,
    evidence_id UUID NOT NULL,
    assessor_type TEXT NOT NULL
        CHECK (assessor_type IN ('PRA', 'IRA', 'InRA', 'CRA')),
    raw_score DOUBLE,
    calibrated_score DOUBLE,
    uncertainty DOUBLE,
    calibration_version TEXT,
    feature_refs JSON,
    availability_state TEXT NOT NULL DEFAULT 'AVAILABLE',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS eligibility_decisions (
    decision_id UUID PRIMARY KEY,
    instance_id UUID NOT NULL,
    evidence_id UUID NOT NULL,
    content_version INTEGER NOT NULL,
    state TEXT NOT NULL
        CHECK (state IN ('ADMITTED', 'REJECTED', 'ESCALATED', 'NOT_SELECTED')),
    reason_codes JSON,
    mandatory_assessments_present BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE OR REPLACE VIEW latest_eligibility_decisions AS
SELECT *
FROM eligibility_decisions
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY evidence_id, content_version
    ORDER BY created_at DESC
) = 1;

CREATE TABLE IF NOT EXISTS evidence_graph_edges (
    edge_id UUID PRIMARY KEY,
    query_id UUID NOT NULL,
    source_node_id UUID NOT NULL,
    target_node_id UUID NOT NULL,
    edge_type TEXT NOT NULL
        CHECK (edge_type IN (
            'SUPPORTS', 'CONTRADICTS', 'DERIVED_FROM',
            'SAME_ORIGIN', 'SUPERSEDES', 'OVERLAPS', 'CONTAINS'
        )),
    confidence DOUBLE,
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiment_snapshots (
    snapshot_id UUID PRIMARY KEY,
    git_commit TEXT,
    config_hash TEXT,
    calibration_version TEXT,
    benchmark_name TEXT NOT NULL,
    metrics_json JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for fast registry & version lookups
CREATE INDEX IF NOT EXISTS idx_evidence_records_document_id ON evidence_records(document_id);
CREATE INDEX IF NOT EXISTS idx_evidence_records_parent_chunk_id ON evidence_records(parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_evidence_records_chunk_id ON evidence_records(chunk_id);
CREATE INDEX IF NOT EXISTS idx_evidence_instances_query_id ON evidence_instances(query_id);
CREATE INDEX IF NOT EXISTS idx_eligibility_decisions_ev_ver ON eligibility_decisions(evidence_id, content_version);
CREATE INDEX IF NOT EXISTS idx_evidence_graph_edges_query_id ON evidence_graph_edges(query_id);
