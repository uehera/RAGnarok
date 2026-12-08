#!/usr/bin/env python3
"""
Stage C.1.6.2 — Verification Semantics & Manual-Review Union Reconciliation.

100% local, zero external API calls, zero modifications to v1/v2/C1.6/C1.6.1 artifacts.
Reads existing C1.6 enrichment, C1.6 cache, and C1.6.1 retry cache to produce:
- RAGNAROK_SCIFACT_PUBLISHER_VERIFICATION_C1_6_2.csv
- RAGNAROK_C1_6_2_MANUAL_REVIEW_RECONCILIATION.csv
- RAGNAROK_SCIFACT_BIBLIOGRAPHIC_ENRICHMENT_C1_6_2.jsonl
- RAGNAROK_PUBLISHER_IDENTITY_CATALOG_C1_6_2.csv
- RAGNAROK_C1_6_2_CORRECTION_LOG.csv
"""

from __future__ import annotations

import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ragnarok.calibration import (
    CalibrationDatasetRecord,
    group_aware_calibration_split,
    normalize_publisher_identity,
    to_calibration_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"
C16_CACHE = RAES / "caches/bibliographic-lookup-c1-6"
RETRY_CACHE = RAES / "caches/bibliographic-retry-c1-6-1"

_NON_PUBLISHER_TOKENS = frozenset(
    {
        "semanticscholar",
        "semantic scholar",
        "crossref",
        "pubmed",
        "arxiv",
        "biorxiv",
        "medrxiv",
    }
)


def _norm_title(t: str | None) -> str:
    if not t:
        return ""
    unescaped = html.unescape(t)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", unescaped.lower())).strip()


def _is_formatting_only_venue_diff(cr_venue: str, s2_venue: str) -> bool:
    """True if Crossref vs S2 venue differs only by HTML entities, punctuation, or leading 'The'."""
    nc = re.sub(r"^the\s+", "", _norm_title(cr_venue))
    ns = re.sub(r"^the\s+", "", _norm_title(s2_venue))
    return bool(nc and ns and (nc == ns or nc in ns or ns in nc))


def main() -> None:
    sf_rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    sf_corpus = {
        str(r["_id"]): str(r.get("title") or "")
        for r in pq.read_table("data/benchmarks/scifact/corpus.parquet").to_pylist()
    }

    pub_ver_rows: list[list[Any]] = []
    review_rows: list[list[Any]] = []
    enriched_c162_lines: list[str] = []
    correction_rows: list[list[Any]] = []

    review_sets: dict[str, set[str]] = defaultdict(set)
    recovered_ids: set[str] = set()
    recovered_still_review: set[str] = set()
    recovered_cleared: set[str] = set()

    pub_status_counts: Counter[str] = Counter()
    doi_status_counts: Counter[str] = Counter()
    venue_status_counts: Counter[str] = Counter()
    prov_status_counts: Counter[str] = Counter()

    conflict_24_pub_verified = 0
    material_publisher_conflicts = 0
    corpus_id_only_cases: list[dict[str, Any]] = []
    verified_pub_by_id: dict[str, str] = {}
    pub_catalog: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"raw_aliases": set(), "verified_count": 0, "partial_count": 0, "conflict_count": 0}
    )

    for r in sf_rows:
        rid = r["record_id"]
        cid = r["original_source_id"]
        local_title = sf_corpus[cid]
        doi = r.get("doi")

        s2_file = C16_CACHE / "s2" / f"{cid}.json"
        s2_cached = json.loads(s2_file.read_text(encoding="utf-8")) if s2_file.exists() else {}
        s2_data = s2_cached.get("data")

        cr_cached: dict[str, Any] = {}
        retry_cached: dict[str, Any] = {}
        retry_recovered = False
        if doi:
            safe_doi = re.sub(r"[^A-Za-z0-9._-]", "_", doi)
            cr_f = C16_CACHE / "crossref" / f"{safe_doi}.json"
            if cr_f.exists():
                cr_cached = json.loads(cr_f.read_text(encoding="utf-8"))
            rt_f = RETRY_CACHE / f"{safe_doi}.json"
            if rt_f.exists():
                retry_cached = json.loads(rt_f.read_text(encoding="utf-8"))
                if retry_cached.get("status") == 200 and cr_cached.get("status") != 200:
                    retry_recovered = True
                    recovered_ids.add(rid)

        effective_cr = retry_cached if retry_recovered else cr_cached
        cr_status = effective_cr.get("status")
        cr_msg = effective_cr.get("data") if cr_status == 200 else None

        # Title correspondence
        s2_title = str((s2_data or {}).get("title") or "")
        s2_title_match = bool(s2_title and _norm_title(local_title) == _norm_title(s2_title))
        cr_titles = (cr_msg or {}).get("title") or [] if isinstance(cr_msg, dict) else []
        cr_title = str(cr_titles[0]) if cr_titles else ""
        cr_title_match = bool(cr_title and _norm_title(local_title) == _norm_title(cr_title))

        # B3. DOI verification
        if not doi:
            doi_status = "UNKNOWN"
        elif cr_msg and (s2_title_match or cr_title_match):
            doi_status = "VERIFIED"
        elif cr_msg and not s2_title_match and not cr_title_match:
            doi_status = "CONFLICT"
        else:
            doi_status = "UNVERIFIED"

        # B4. Semantic Scholar publisher availability
        if s2_data is None:
            s2_pub_val = ""
            s2_pub_status = "LOOKUP_FAILED"
        else:
            s2_pub_val = str((s2_data.get("publicationVenue") or {}).get("publisher") or "").strip()
            s2_pub_status = "PRESENT" if s2_pub_val else "ABSENT"

        # B1. Publisher verification (independent of venue formatting & S2 publisher absence!)
        cr_pub_raw = (
            str((cr_msg or {}).get("publisher") or "").strip() if isinstance(cr_msg, dict) else ""
        )
        cr_pub_norm = normalize_publisher_identity(cr_pub_raw) if cr_pub_raw else None
        is_platform_not_pub = bool(cr_pub_norm and cr_pub_norm in _NON_PUBLISHER_TOKENS)

        if s2_data is None:
            pub_status = "UNKNOWN"
        elif not doi or not cr_msg:
            pub_status = "UNKNOWN" if not doi else "UNVERIFIED"
        elif doi_status != "VERIFIED" or not cr_pub_raw or is_platform_not_pub:
            pub_status = "UNVERIFIED"
        elif s2_pub_status == "PRESENT" and normalize_publisher_identity(s2_pub_val) != cr_pub_norm:
            pub_status = "CONFLICT"
            material_publisher_conflicts += 1
        else:
            pub_status = "VERIFIED"

        if (
            r["match_status"] == "CONFLICT_REVIEW"
            and r["provenance_status"] == "PARTIALLY_VERIFIED"
            and pub_status == "VERIFIED"
        ):
            conflict_24_pub_verified += 1

        # B2. Venue verification (decoupled from publisher!)
        cr_j_list = (cr_msg or {}).get("container-title") or [] if isinstance(cr_msg, dict) else []
        cr_venue = str(cr_j_list[0]).strip() if cr_j_list else ""
        s2_venue = str(
            ((s2_data or {}).get("publicationVenue") or {}).get("name")
            or (s2_data or {}).get("venue")
            or ""
        ).strip()
        if not cr_venue and not s2_venue:
            venue_status = "UNKNOWN"
        elif cr_venue and s2_venue:
            if _is_formatting_only_venue_diff(cr_venue, s2_venue):
                venue_status = "VERIFIED"
            else:
                venue_status = "CONFLICT"
        elif (cr_venue and doi_status == "VERIFIED") or (s2_venue and s2_title_match):
            venue_status = "PARTIALLY_VERIFIED"
        else:
            venue_status = "UNVERIFIED"

        # C3. Inspect CORPUS_ID_ONLY cases
        if r["match_status"] == "CORPUS_ID_ONLY":
            corpus_id_only_cases.append(
                {
                    "record_id": rid,
                    "doi": doi,
                    "s2_title_match": s2_title_match,
                    "cr_title_match": cr_title_match,
                    "provenance_status": r["provenance_status"],
                    "local_title": local_title[:80],
                    "s2_title": s2_title[:80],
                }
            )

        # Workstream D: Explicit reason sets R_i
        reasons: list[str] = []
        if s2_data is None:
            reasons.append("S2_NULL")
            review_sets["S2_NULL"].add(rid)
        if r["provenance_status"] == "AMBIGUOUS_MATCH" or (
            not s2_title_match and not cr_title_match and s2_data is not None
        ):
            reasons.append("AMBIGUOUS_TITLE_MATCH")
            review_sets["AMBIGUOUS_TITLE_MATCH"].add(rid)
        if venue_status == "CONFLICT":
            reasons.append("VENUE_CONFLICT")
            review_sets["VENUE_CONFLICT"].add(rid)
        if pub_status == "CONFLICT":
            reasons.append("PUBLISHER_CONFLICT")
            review_sets["PUBLISHER_CONFLICT"].add(rid)
        if cr_status == 429:
            reasons.append("PERSISTENT_CROSSREF_429")
            review_sets["PERSISTENT_CROSSREF_429"].add(rid)
        elif cr_status == 404:
            reasons.append("CROSSREF_404")
            review_sets["CROSSREF_404"].add(rid)
        if not doi and s2_data is not None:
            reasons.append("MISSING_DOI")
            review_sets["MISSING_DOI"].add(rid)
        if (
            pub_status in {"UNVERIFIED", "UNKNOWN"}
            and s2_data is not None
            and cr_status not in {429, 404}
        ):
            reasons.append("MISSING_OR_UNVERIFIED_PUBLISHER")
            review_sets["MISSING_OR_UNVERIFIED_PUBLISHER"].add(rid)

        corrected_review = len(reasons) > 0
        if retry_recovered:
            if corrected_review:
                recovered_still_review.add(rid)
            else:
                recovered_cleared.add(rid)

        # Record counts
        pub_status_counts[pub_status] += 1
        doi_status_counts[doi_status] += 1
        venue_status_counts[venue_status] += 1
        prov_status_counts[r["provenance_status"]] += 1

        if pub_status == "VERIFIED" and cr_pub_norm:
            verified_pub_by_id[rid] = cr_pub_norm
            pub_catalog[cr_pub_norm]["raw_aliases"].add(cr_pub_raw)
            pub_catalog[cr_pub_norm]["verified_count"] += 1
        elif pub_status == "CONFLICT" and cr_pub_norm:
            pub_catalog[cr_pub_norm]["raw_aliases"].add(cr_pub_raw)
            pub_catalog[cr_pub_norm]["conflict_count"] += 1

        ev_refs = [f"s2:{cid}.json"]
        if doi:
            ev_refs.append(f"{'retry' if retry_recovered else 'crossref'}:{doi}")

        if "publisher_identity" in r["verified_fields"] or pub_status == "VERIFIED":
            pub_ver_rows.append(
                [
                    rid,
                    doi or "",
                    doi_status,
                    cr_title,
                    cr_pub_raw,
                    pub_status,
                    s2_pub_val or "ABSENT",
                    s2_pub_status,
                    "EXACT" if s2_title_match else "MISMATCH_OR_ABSENT",
                    venue_status,
                    r["provenance_status"],
                    corrected_review,
                    " | ".join(ev_refs),
                    f"DOI={doi_status}, Pub={pub_status}, Venue={venue_status}, RetryRecovered={retry_recovered}",
                ]
            )

        review_rows.append(
            [
                rid,
                " | ".join(reasons) if reasons else "NONE",
                r["review_required"],
                corrected_review,
                retry_recovered,
                " | ".join(reasons) if reasons else "NONE",
                f"Union set membership across R_i; retry_recovered={retry_recovered}",
            ]
        )

        # Track additive corrections vs original C1.6 artifact
        if bool(r["review_required"]) != corrected_review:
            correction_rows.append(
                [
                    "review_required",
                    str(r["review_required"]),
                    str(corrected_review),
                    rid,
                    "Recomputed from decoupled field-level checks + C1.6.1 Crossref retry recoveries",
                    " | ".join(ev_refs),
                    "Stage_C1_6_2",
                ]
            )
        if ("publisher_identity" in r["verified_fields"]) != (pub_status == "VERIFIED"):
            correction_rows.append(
                [
                    "publisher_verification_status",
                    "VERIFIED_IN_C16"
                    if "publisher_identity" in r["verified_fields"]
                    else "UNVERIFIED_IN_C16",
                    pub_status,
                    rid,
                    "Decoupled publisher verification from venue formatting conflicts & recovered retries",
                    " | ".join(ev_refs),
                    "Stage_C1_6_2",
                ]
            )

        c162_obj = {
            **r,
            "publisher_verification_status": pub_status,
            "venue_verification_status": venue_status,
            "doi_verification_status": doi_status,
            "semantic_scholar_publisher_status": s2_pub_status,
            "audit_review_required": corrected_review,
            "audit_evidence_references": ev_refs,
            "audit_rationale": f"Decoupled audit: doi={doi_status}, pub={pub_status}, venue={venue_status}, s2_pub={s2_pub_status}, retry_recovered={retry_recovered}",
            "audit_version": "c1.6.2-v1",
        }
        enriched_c162_lines.append(json.dumps(c162_obj))

    # Write 5 C1.6.2 data artifacts
    with (RAES / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "record_id",
                "doi",
                "doi_verification_status",
                "crossref_title",
                "crossref_publisher_raw",
                "publisher_verification_status",
                "semantic_scholar_publisher",
                "semantic_scholar_publisher_status",
                "s2_title_match_status",
                "venue_verification_status",
                "record_provenance_status",
                "review_required",
                "evidence_references",
                "audit_rationale",
            ]
        )
        w.writerows(pub_ver_rows)

    with (RAES / "c1/c1-audits/c1-6-2-manual-review-reconciliation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "record_id",
                "review_reasons",
                "previous_review_required",
                "corrected_review_required",
                "retry_recovered",
                "unresolved_evidence",
                "resolution_rationale",
            ]
        )
        w.writerows(review_rows)

    (RAES / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl").write_text(
        "\n".join(enriched_c162_lines) + "\n", encoding="utf-8"
    )

    with (RAES / "c1/provenance/publisher-identity-catalog-c1-6-2.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "normalized_publisher_identity",
                "raw_aliases",
                "alias_count",
                "verified_record_count",
                "conflict_record_count",
                "normalization_status",
            ]
        )
        for norm_p, info in sorted(pub_catalog.items(), key=lambda kv: -kv[1]["verified_count"]):
            aliases = sorted(info["raw_aliases"])
            w.writerow(
                [
                    norm_p,
                    " | ".join(aliases),
                    len(aliases),
                    info["verified_count"],
                    info["conflict_count"],
                    "STRING_NORMALIZED_SINGLE_ALIAS"
                    if len(aliases) == 1
                    else "STRING_NORMALIZED_MULTI_ALIAS",
                ]
            )

    with (RAES / "c1/c1-audits/c1-6-2-correction-log.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "original_field",
                "original_value",
                "corrected_value",
                "record_id",
                "reason",
                "evidence",
                "audit_stage",
            ]
        )
        w.writerows(correction_rows)

    # Workstream H: Recompute strict VERIFIED-only grouping simulation
    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in Path("data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    base_samples = to_calibration_samples(v2_recs)
    base_split = group_aware_calibration_split(
        base_samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    sim_samples = [
        s.model_copy(update={"publisher_identity": verified_pub_by_id.get(s.sample_id)})
        for s in base_samples
    ]
    sim_split = group_aware_calibration_split(
        sim_samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )

    base_split_of = {}
    for sname, slist in [
        ("cal", base_split.calibration),
        ("dev", base_split.dev),
        ("eval", base_split.evaluation),
    ]:
        for s in slist:
            base_split_of[s.sample_id] = sname
    pub_splits: dict[str, set[str]] = defaultdict(set)
    for s in sim_samples:
        if s.publisher_identity:
            pub_splits[s.publisher_identity].add(base_split_of[s.sample_id])

    union_review = set().union(*review_sets.values()) if review_sets else set()
    print(
        json.dumps(
            {
                "doi_status_counts": dict(doi_status_counts),
                "pub_status_counts": dict(pub_status_counts),
                "venue_status_counts": dict(venue_status_counts),
                "prov_status_counts": dict(prov_status_counts),
                "conflict_24_pub_verified": conflict_24_pub_verified,
                "material_publisher_conflicts": material_publisher_conflicts,
                "corpus_id_only_count": len(corpus_id_only_cases),
                "corpus_id_only_sample": corpus_id_only_cases[:3],
                "review_sets_counts": {k: len(v) for k, v in sorted(review_sets.items())},
                "union_review_count": len(union_review),
                "retry_recovered_count": len(recovered_ids),
                "recovered_cleared_count": len(recovered_cleared),
                "recovered_still_review_count": len(recovered_still_review),
                "distinct_verified_publishers": len(pub_catalog),
                "grouping": {
                    "base_groups": base_split.audit.final_independent_groups
                    if base_split.audit
                    else None,
                    "projected_groups": sim_split.audit.final_independent_groups
                    if sim_split.audit
                    else None,
                    "merged_groups": (
                        base_split.audit.final_independent_groups
                        - sim_split.audit.final_independent_groups
                    )
                    if (base_split.audit and sim_split.audit)
                    else None,
                    "assigned_to_verified_pub": len(verified_pub_by_id),
                    "excluded_from_verified_pub": len(sim_samples) - len(verified_pub_by_id),
                    "split_boundary_collisions": sum(
                        1 for sp in pub_splits.values() if len(sp) > 1
                    ),
                },
                "correction_log_count": len(correction_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
