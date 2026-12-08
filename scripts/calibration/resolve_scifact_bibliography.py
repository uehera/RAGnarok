#!/usr/bin/env python3
"""
Stage C.1.6 — Controlled External Bibliographic Resolver for SciFact (350 records).

1. Queries Semantic Scholar Graph API batch endpoint using CorpusId:<_id> (cached).
2. Queries Crossref Works API for each recovered DOI with polite rate-limiting (cached).
3. Performs field-level validation & conflict detection without fuzzy title guessing.
Zero external LLM / Groq calls.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ragnarok.calibration import CalibrationDatasetRecord, normalize_publisher_identity

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"
CACHE_ROOT = RAES / "caches/bibliographic-lookup-c1-6"
S2_BATCH_URL = (
    "https://api.semanticscholar.org/graph/v1/paper/batch"
    "?fields=paperId,externalIds,title,authors,year,venue,publicationVenue,publicationTypes,url"
)
USER_AGENT = (
    "RAGnarok-Research-Audit/1.0 (https://github.com/ragnarok-rag; mailto:research@example.org)"
)


def _norm_title(t: str | None) -> str:
    if not t:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", t.lower())).strip()


def _fetch_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    max_retries: int = 2,
) -> tuple[int, Any, str | None]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return resp.status, body, None
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            return exc.code, None, f"HTTPError {exc.code}: {exc.reason}"
        except Exception as exc:
            if attempt < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            return 0, None, f"{type(exc).__name__}: {exc}"
    return 0, None, "Max retries exceeded"


def main() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    (CACHE_ROOT / "s2").mkdir(parents=True, exist_ok=True)
    (CACHE_ROOT / "crossref").mkdir(parents=True, exist_ok=True)

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in Path("data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    scifact_recs = [r for r in v2_recs if r.record_id.startswith("scifact:")]
    sf_corpus = {
        str(row["_id"]): row
        for row in pq.read_table("data/benchmarks/scifact/corpus.parquet").to_pylist()
    }

    stats = {
        "s2_requests": 0,
        "s2_cache_hits": 0,
        "s2_failures": 0,
        "crossref_requests": 0,
        "crossref_cache_hits": 0,
        "crossref_failures": 0,
        "rate_limit_events": 0,
    }

    # 1. Semantic Scholar Batch Lookup (cached per CorpusId)
    missing_ids: list[str] = []
    s2_data: dict[str, Any] = {}
    for r in scifact_recs:
        cid = r.record_id.split(":", 1)[1]
        c_file = CACHE_ROOT / "s2" / f"{cid}.json"
        if c_file.exists():
            stats["s2_cache_hits"] += 1
            s2_data[cid] = json.loads(c_file.read_text(encoding="utf-8"))
        else:
            missing_ids.append(cid)

    if missing_ids:
        # Query in chunks of 150 to avoid payload/timeout limits
        for start in range(0, len(missing_ids), 150):
            batch = missing_ids[start : start + 150]
            stats["s2_requests"] += 1
            status, body, err = _fetch_json(
                S2_BATCH_URL,
                method="POST",
                payload={"ids": [f"CorpusId:{cid}" for cid in batch]},
            )
            if status == 429:
                stats["rate_limit_events"] += 1
            if body is None or not isinstance(body, list):
                stats["s2_failures"] += 1
                for cid in batch:
                    rec_cache = {
                        "status": status,
                        "error": err,
                        "retrieved_at_utc": datetime.now(UTC).isoformat(),
                        "data": None,
                    }
                    (CACHE_ROOT / "s2" / f"{cid}.json").write_text(
                        json.dumps(rec_cache, indent=2), encoding="utf-8"
                    )
                    s2_data[cid] = rec_cache
            else:
                for cid, item in zip(batch, body, strict=True):
                    rec_cache = {
                        "status": status,
                        "error": None,
                        "retrieved_at_utc": datetime.now(UTC).isoformat(),
                        "data": item,
                    }
                    (CACHE_ROOT / "s2" / f"{cid}.json").write_text(
                        json.dumps(rec_cache, indent=2), encoding="utf-8"
                    )
                    s2_data[cid] = rec_cache
            time.sleep(1.0)

    # 2. Crossref Lookup for recovered DOIs (cached per sanitized DOI)
    cr_data: dict[str, Any] = {}
    for cid in [r.record_id.split(":", 1)[1] for r in scifact_recs]:
        s2_item = (s2_data.get(cid) or {}).get("data") or {}
        ext_ids = s2_item.get("externalIds") or {}
        doi = ext_ids.get("DOI")
        if not doi:
            continue
        safe_doi = re.sub(r"[^A-Za-z0-9._-]", "_", doi)
        cr_file = CACHE_ROOT / "crossref" / f"{safe_doi}.json"
        if cr_file.exists():
            stats["crossref_cache_hits"] += 1
            cr_data[doi] = json.loads(cr_file.read_text(encoding="utf-8"))
        else:
            stats["crossref_requests"] += 1
            url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
            status, body, err = _fetch_json(url, method="GET")
            if status == 429:
                stats["rate_limit_events"] += 1
            if status != 200 or not isinstance(body, dict):
                stats["crossref_failures"] += 1
            msg = body.get("message") if isinstance(body, dict) else None
            rec_cache = {
                "status": status,
                "error": err,
                "retrieved_at_utc": datetime.now(UTC).isoformat(),
                "data": msg,
            }
            cr_file.write_text(json.dumps(rec_cache, indent=2), encoding="utf-8")
            cr_data[doi] = rec_cache
            time.sleep(0.08)

    # 3. Validate & Build RAGNAROK_SCIFACT_BIBLIOGRAPHIC_ENRICHMENT.jsonl
    out_lines: list[str] = []
    conflicts: list[dict[str, Any]] = []
    counts = {
        "verified_doi": 0,
        "verified_journal_or_venue": 0,
        "verified_publisher": 0,
        "partial_metadata": 0,
        "ambiguous_match": 0,
        "unknown": 0,
    }

    for r in scifact_recs:
        cid = r.record_id.split(":", 1)[1]
        local_row = sf_corpus[cid]
        local_title = str(local_row.get("title") or "")
        s2_item = (s2_data.get(cid) or {}).get("data")
        ts_now = datetime.now(UTC).isoformat()

        if not s2_item:
            counts["unknown"] += 1
            enriched = {
                "record_id": r.record_id,
                "source_dataset": "beir/scifact",
                "original_source_id": cid,
                "provenance_status": "UNKNOWN",
                "raw_publisher_identity": "UNKNOWN",
                "normalized_publisher_identity": "UNKNOWN",
                "organization_type": "UNKNOWN",
                "doi": None,
                "journal_or_venue": None,
                "authors": [],
                "publication_year": None,
                "official_publication_url": None,
                "verification_method": "s2_corpus_id_batch_lookup",
                "verification_sources": ["data/benchmarks/scifact/corpus.parquet"],
                "verified_fields": ["original_source_id", "local_title"],
                "unverified_fields": ["doi", "journal_or_venue", "publisher_identity"],
                "match_status": "NO_S2_MATCH",
                "match_rationale": "Semantic Scholar CorpusId lookup returned null/error.",
                "retrieval_timestamp": ts_now,
                "review_required": True,
            }
            out_lines.append(json.dumps(enriched))
            continue

        s2_title = str(s2_item.get("title") or "")
        title_match = _norm_title(local_title) == _norm_title(s2_title)
        ext_ids = s2_item.get("externalIds") or {}
        doi = ext_ids.get("DOI")
        cr_msg = (cr_data.get(doi) or {}).get("data") if doi else None

        cr_titles = cr_msg.get("title") or [] if isinstance(cr_msg, dict) else []
        cr_title = str(cr_titles[0]) if cr_titles else ""
        cr_title_match = bool(cr_title and _norm_title(local_title) == _norm_title(cr_title))

        raw_pub = str(cr_msg.get("publisher") or "").strip() if isinstance(cr_msg, dict) else ""
        cr_journal_list = cr_msg.get("container-title") or [] if isinstance(cr_msg, dict) else []
        cr_journal = str(cr_journal_list[0]).strip() if cr_journal_list else ""
        s2_venue = str(
            (s2_item.get("publicationVenue") or {}).get("name") or s2_item.get("venue") or ""
        ).strip()

        journal = cr_journal or s2_venue or None
        pub_year = s2_item.get("year")
        authors = [str(a.get("name")) for a in (s2_item.get("authors") or []) if a.get("name")]
        official_url = (cr_msg.get("URL") if isinstance(cr_msg, dict) else None) or s2_item.get(
            "url"
        )

        # Conflict check between Crossref container-title and S2 venue
        has_conflict = False
        if cr_journal and s2_venue and _norm_title(cr_journal) != _norm_title(s2_venue):
            # Only flag if neither is substring of the other (to distinguish abbreviation vs conflict)
            nj, nv = _norm_title(cr_journal), _norm_title(s2_venue)
            if nj not in nv and nv not in nj:
                has_conflict = True
                conflicts.append(
                    {
                        "record_id": r.record_id,
                        "doi": doi,
                        "crossref_journal": cr_journal,
                        "s2_venue": s2_venue,
                        "crossref_publisher": raw_pub,
                    }
                )

        doi_verified = bool(doi and cr_msg and (title_match or cr_title_match))
        journal_verified = bool(journal and (doi_verified or title_match))
        pub_verified = bool(raw_pub and doi_verified)

        if doi_verified:
            counts["verified_doi"] += 1
        if journal_verified:
            counts["verified_journal_or_venue"] += 1
        if pub_verified:
            counts["verified_publisher"] += 1
        else:
            counts["partial_metadata"] += 1

        verified_fields = ["original_source_id", "local_title"]
        unverified_fields: list[str] = []
        if doi_verified:
            verified_fields.append("doi")
        else:
            unverified_fields.append("doi")
        if journal_verified:
            verified_fields.append("journal_or_venue")
        else:
            unverified_fields.append("journal_or_venue")
        if pub_verified:
            verified_fields.append("publisher_identity")
        else:
            unverified_fields.append("publisher_identity")

        prov_status = (
            "VERIFIED"
            if (doi_verified and pub_verified and not has_conflict)
            else "PARTIALLY_VERIFIED"
        )
        if not title_match and doi and not cr_title_match:
            prov_status = "AMBIGUOUS_MATCH"
            counts["ambiguous_match"] += 1

        enriched = {
            "record_id": r.record_id,
            "source_dataset": "beir/scifact",
            "original_source_id": cid,
            "provenance_status": prov_status,
            "raw_publisher_identity": raw_pub if pub_verified else "UNKNOWN",
            "normalized_publisher_identity": (
                normalize_publisher_identity(raw_pub) if pub_verified else "UNKNOWN"
            ),
            "organization_type": "PUBLISHER"
            if pub_verified
            else ("JOURNAL" if journal_verified else "UNKNOWN"),
            "doi": doi,
            "journal_or_venue": journal,
            "authors": authors,
            "publication_year": pub_year,
            "official_publication_url": official_url,
            "verification_method": "s2_corpus_id_plus_crossref_doi",
            "verification_sources": (
                ["SemanticScholar", "Crossref"] if cr_msg else ["SemanticScholar"]
            ),
            "verified_fields": verified_fields,
            "unverified_fields": unverified_fields,
            "match_status": "CONFLICT_REVIEW"
            if has_conflict
            else ("EXACT_ID_AND_TITLE" if title_match else "CORPUS_ID_ONLY"),
            "match_rationale": f"S2 CorpusId:{cid} title_match={title_match}, crossref_doi={bool(cr_msg)}, cr_title_match={cr_title_match}.",
            "retrieval_timestamp": ts_now,
            "review_required": bool(
                has_conflict or not pub_verified or prov_status == "AMBIGUOUS_MATCH"
            ),
        }
        out_lines.append(json.dumps(enriched))

    (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl").write_text(
        "\n".join(out_lines) + "\n", encoding="utf-8"
    )
    (CACHE_ROOT / "run_stats.json").write_text(
        json.dumps({"stats": stats, "counts": counts, "conflicts": conflicts}, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps({"stats": stats, "counts": counts, "conflicts_count": len(conflicts)}, indent=2)
    )


if __name__ == "__main__":
    main()
