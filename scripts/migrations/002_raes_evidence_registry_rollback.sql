-- Rollback for 002_raes_evidence_registry.sql
-- Leaves legacy documents, parent_chunks, chunks, and processing_jobs intact.

DROP VIEW IF EXISTS latest_eligibility_decisions;
DROP TABLE IF EXISTS experiment_snapshots;
DROP TABLE IF EXISTS evidence_graph_edges;
DROP TABLE IF EXISTS eligibility_decisions;
DROP TABLE IF EXISTS evidence_assessments;
DROP TABLE IF EXISTS evidence_instances;
DROP TABLE IF EXISTS evidence_records;
