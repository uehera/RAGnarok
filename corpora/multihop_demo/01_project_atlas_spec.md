# Project Atlas — Core Specification (v1.0)

**Lead Architect:** Dr. Elena Vance
**Deployment Region:** EU-Central (Frankfurt)
**Relational Metadata Store:** DuckDB 1.2 (embedded ACID storage)

## Latency & Reliability Targets
- Initial production SLA sets a **120 ms p95 retrieval latency budget** for single-hop queries.
- All document evidence records must be checksummed with SHA-256 before entering context assembly.
