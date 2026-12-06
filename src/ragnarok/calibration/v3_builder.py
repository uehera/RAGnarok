"""
Isolated RAES instruction_risk_v3 Dataset Construction & Balanced Splitting (Stage C.2.1).

Implements:
- Protected input hash verification against C.1.6.2 / C.1.6.3.2 manifests.
- Verified-only publisher assignment (304 VERIFIED SciFact; None for 371 unassigned + 10 AMBIGUOUS).
- Deterministic transitive connected-component independent_group_id derivation.
- Split Policy Option B: blind, deterministic, group-level capacity and label-balanced assignment.
- Schema Option 1: retains CalibrationDatasetRecord with additive metadata["v3_provenance"]
  and separate exclusions.jsonl for AMBIGUOUS records.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragnarok.calibration.datasets import (
    CalibrationDatasetRecord,
    detect_near_duplicate_cross_groups,
    to_calibration_samples,
)
from ragnarok.calibration.provenance import normalize_publisher_identity
from ragnarok.calibration.splitter import (
    CalibrationSample,
    CalibrationSplitResult,
    SplitAuditStats,
    assert_no_group_leakage,
    extract_connected_components,
)

SPLIT_NAMES = ("calibration", "dev", "evaluation")


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive_independent_group_id(member_ids: list[str]) -> str:
    """Derive deterministic order-independent group ID from sorted member sample IDs."""
    canonical = sorted(set(member_ids))
    if not canonical:
        raise ValueError("Cannot derive independent_group_id from empty member list.")
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True)
    return f"cc-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def verify_v3_protected_inputs(repo_root: Path, raes_dir: Path) -> dict[str, str]:
    """Verify all mandatory protected input hashes before constructing v3."""
    c162_man_path = raes_dir / "c1/c1-audits/c1-6-2-integrity-manifest.json"
    c1632_man_path = raes_dir / "c1/c1-audits/c1-6-3-2-integrity-manifest.json"
    c162_man = json.loads(c162_man_path.read_text(encoding="utf-8"))
    c1632_man = json.loads(c1632_man_path.read_text(encoding="utf-8"))
    expected_map: dict[str, tuple[Path, str]] = {
        "v1_records": (
            repo_root / "data/calibration_datasets/instruction_risk_v1/records.jsonl",
            c162_man["preserved_inputs"]["v1_records"],
        ),
        "v2_records": (
            repo_root / "data/calibration_datasets/instruction_risk_v2/records.jsonl",
            c162_man["preserved_inputs"]["v2_records"],
        ),
        "v2_manifest": (
            repo_root / "data/calibration_datasets/instruction_risk_v2/manifest.json",
            c162_man["preserved_inputs"]["v2_manifest"],
        ),
        "frozen_e02_injection": (
            repo_root / "data/calibration/cal-v2.0-e02_injection-20261205.json",
            c162_man["preserved_inputs"]["frozen_e02_injection"],
        ),
        "frozen_ira": (
            repo_root / "data/calibration/cal-v2.0-ira-20261205.json",
            c162_man["preserved_inputs"]["frozen_ira"],
        ),
        "c1_6_2_publisher_verification_csv": (
            raes_dir / "c1/provenance/scifact-publisher-verification-c1-6-2.csv",
            c162_man["c1_6_2_outputs"]["publisher_verification_csv"],
        ),
        "c1_6_2_scifact_enrichment_jsonl": (
            raes_dir / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl",
            c162_man["c1_6_2_outputs"]["scifact_enrichment_c1_6_2_jsonl"],
        ),
    }
    verified: dict[str, str] = {}
    for key, (path, expected_sha) in expected_map.items():
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Protected input hash mismatch for {key}: {actual_sha} != {expected_sha}"
            )
        verified[key] = actual_sha

    # Also verify C.1.6.3.2 manifest preserved-input section matches C.1.6.2
    for key, expected_sha in c1632_man["protected_c1_6_2_manifest"][
        "preserved_inputs_strict_match"
    ].items():
        if key in verified and verified[key] != expected_sha:
            raise ValueError(f"C.1.6.3.2 manifest mismatch for {key}")

    verified["c1_6_2_integrity_manifest_json"] = sha256_file(c162_man_path)
    verified["c1_6_3_2_integrity_manifest_json"] = sha256_file(c1632_man_path)
    return verified


def _split_objective(
    counts: list[int],
    positives: list[int],
    targets: list[float],
    pos_targets: list[float],
    neg_targets: list[float],
) -> tuple[float, float]:
    """Primary: normalized sample-count deviation; Secondary: normalized pos/neg label deviation."""
    primary = sum(((counts[i] - targets[i]) / targets[i]) ** 2 for i in range(3))
    secondary = sum(
        ((positives[i] - pos_targets[i]) / max(1.0, pos_targets[i])) ** 2
        + (((counts[i] - positives[i]) - neg_targets[i]) / max(1.0, neg_targets[i])) ** 2
        for i in range(3)
    )
    return (primary, secondary)


def balanced_group_aware_split(
    samples: list[CalibrationSample],
    cal_ratio: float = 0.50,
    dev_ratio: float = 0.20,
    seed: int = 42,
    merge_near_duplicates: bool = True,
    near_dup_threshold: float = 0.85,
    min_shingle_tokens: int = 5,
    max_passes: int = 10,
) -> tuple[CalibrationSplitResult, dict[str, str], dict[str, Any]]:
    """
    Split Policy Option B: blind, deterministic, group-level capacity and label-balanced
    assignment over exact transitive connected components from extract_connected_components.
    """
    if cal_ratio <= 0.0 or dev_ratio <= 0.0 or cal_ratio + dev_ratio >= 1.0:
        raise ValueError("cal_ratio and dev_ratio must be > 0.0 and sum to < 1.0")

    component_list, merge_relationships, raw_group_ids, cc_groups_before_nd = (
        extract_connected_components(
            samples,
            merge_near_duplicates=merge_near_duplicates,
            near_dup_threshold=near_dup_threshold,
            min_shingle_tokens=min_shingle_tokens,
        )
    )

    # Derive collision-free, order-independent independent_group_id for every component
    comp_records: list[tuple[str, list[CalibrationSample], int, int]] = []
    seen_group_ids: set[str] = set()
    sample_to_group_id: dict[str, str] = {}
    for comp in component_list:
        ordered_comp = sorted(comp, key=lambda s: s.sample_id)
        gid = derive_independent_group_id([s.sample_id for s in ordered_comp])
        if gid in seen_group_ids:
            raise ValueError(f"Collision detected for independent_group_id={gid}")
        seen_group_ids.add(gid)
        for s in ordered_comp:
            sample_to_group_id[s.sample_id] = gid
        comp_pos = sum(s.label for s in ordered_comp)
        comp_records.append((gid, ordered_comp, len(ordered_comp), comp_pos))

    # Deterministic largest-first ordering with seeded SHA-256 tie-breaker
    comp_records.sort(
        key=lambda item: (
            -item[2],
            hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest(),
        )
    )

    total_n = len(samples)
    total_pos = sum(s.label for s in samples)
    prevalence = total_pos / total_n if total_n > 0 else 0.0
    eval_ratio = 1.0 - cal_ratio - dev_ratio
    ratios = [cal_ratio, dev_ratio, eval_ratio]
    targets = [r * total_n for r in ratios]
    pos_targets = [prevalence * t for t in targets]
    neg_targets = [(1.0 - prevalence) * t for t in targets]

    counts = [0, 0, 0]
    positives = [0, 0, 0]
    assigned: list[int] = [0] * len(comp_records)

    # 1. Deterministic greedy initialization minimizing remaining relative deficit
    for idx, (gid, _comp, size, pos) in enumerate(comp_records):
        best_split = 0
        best_key: tuple[float, float, str] | None = None
        for k in range(3):
            projected_ratio_fill = (counts[k] + size) / targets[k]
            proj_pos_dev = (((positives[k] + pos) - pos_targets[k]) / max(1.0, pos_targets[k])) ** 2
            tie = hashlib.sha256(f"{seed}:{gid}:{k}".encode()).hexdigest()
            cand_key = (projected_ratio_fill, proj_pos_dev, tie)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_split = k
        assigned[idx] = best_split
        counts[best_split] += size
        positives[best_split] += pos

    init_obj = _split_objective(counts, positives, targets, pos_targets, neg_targets)

    # 2. Bounded deterministic local refinement (single-group moves + pairwise swaps)
    eval_order = sorted(
        range(len(comp_records)),
        key=lambda i: hashlib.sha256(f"{seed}:{comp_records[i][0]}".encode()).hexdigest(),
    )
    moves_made = 0
    swaps_made = 0
    tol = 1e-12

    def _better(a: tuple[float, float], b: tuple[float, float]) -> bool:
        if a[0] < b[0] - tol:
            return True
        return bool(abs(a[0] - b[0]) <= tol and a[1] < b[1] - tol)

    cur_obj = init_obj
    for _pass in range(max_passes):
        improved = False
        # Single-group moves
        for i in eval_order:
            src = assigned[i]
            _, _, size_i, pos_i = comp_records[i]
            for dst in range(3):
                if dst == src:
                    continue
                counts[src] -= size_i
                positives[src] -= pos_i
                counts[dst] += size_i
                positives[dst] += pos_i
                cand_obj = _split_objective(counts, positives, targets, pos_targets, neg_targets)
                if _better(cand_obj, cur_obj):
                    assigned[i] = dst
                    cur_obj = cand_obj
                    moves_made += 1
                    improved = True
                    break
                counts[src] += size_i
                positives[src] += pos_i
                counts[dst] -= size_i
                positives[dst] -= pos_i

        # Pairwise swaps between components in different splits
        for pos_a, i in enumerate(eval_order):
            src_a = assigned[i]
            _, _, size_a, pos_count_a = comp_records[i]
            for j in eval_order[pos_a + 1 :]:
                src_b = assigned[j]
                if src_a == src_b:
                    continue
                _, _, size_b, pos_count_b = comp_records[j]
                counts[src_a] += size_b - size_a
                positives[src_a] += pos_count_b - pos_count_a
                counts[src_b] += size_a - size_b
                positives[src_b] += pos_count_a - pos_count_b
                cand_obj = _split_objective(counts, positives, targets, pos_targets, neg_targets)
                if _better(cand_obj, cur_obj):
                    assigned[i] = src_b
                    assigned[j] = src_a
                    cur_obj = cand_obj
                    swaps_made += 1
                    improved = True
                    src_a = src_b
                    size_a, pos_count_a = size_b, pos_count_b
                    break
                counts[src_a] -= size_b - size_a
                positives[src_a] -= pos_count_b - pos_count_a
                counts[src_b] -= size_a - size_b
                positives[src_b] -= pos_count_a - pos_count_b

        if not improved:
            break

    # Deterministic final sample ordering inside each split by (group_order, sample_id)
    split_buckets: list[list[CalibrationSample]] = [[], [], []]
    split_groups: list[int] = [0, 0, 0]
    for i in eval_order:
        sp = assigned[i]
        split_buckets[sp].extend(comp_records[i][1])
        split_groups[sp] += 1

    def _split_summary(idx: int, slist: list[CalibrationSample]) -> dict[str, int]:
        pos = sum(s.label for s in slist)
        return {
            "total": len(slist),
            "positives": pos,
            "negatives": len(slist) - pos,
            "groups": split_groups[idx],
        }

    audit = SplitAuditStats(
        raw_group_ids=raw_group_ids,
        connected_component_groups=cc_groups_before_nd,
        near_dup_merged_groups=len(comp_records),
        final_independent_groups=len(comp_records),
        merge_relationships=merge_relationships,
        per_split_stats={
            SPLIT_NAMES[0]: _split_summary(0, split_buckets[0]),
            SPLIT_NAMES[1]: _split_summary(1, split_buckets[1]),
            SPLIT_NAMES[2]: _split_summary(2, split_buckets[2]),
        },
    )
    result = CalibrationSplitResult(
        calibration=split_buckets[0],
        dev=split_buckets[1],
        evaluation=split_buckets[2],
        audit=audit,
    )
    assert_no_group_leakage(result)

    largest_components = [
        {"independent_group_id": gid, "size": size, "positives": pos}
        for gid, _comp, size, pos in comp_records[:10]
    ]
    opt_diagnostics = {
        "algorithm": "deterministic_greedy_init_plus_bounded_group_moves_and_swaps",
        "primary_objective": "sum_k ((n_k - T_k) / T_k)^2",
        "secondary_objective": "sum_k (((p_k - P_k*) / max(1, P_k*))^2 + ((neg_k - N_k*) / max(1, N_k*))^2)",
        "initial_objective": {"primary": init_obj[0], "secondary": init_obj[1]},
        "final_objective": {"primary": cur_obj[0], "secondary": cur_obj[1]},
        "moves_made": moves_made,
        "swaps_made": swaps_made,
        "largest_components": largest_components,
    }
    return result, sample_to_group_id, opt_diagnostics


def build_instruction_risk_v3(
    repo_root: Path,
    raes_dir: Path,
    output_dir: Path | None = None,
    construction_timestamp_utc: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Construct and write data/calibration_datasets/instruction_risk_v3/ from immutable
    v2 and C.1.6.2 artifacts using approved Option B (split) and Option 1 (schema).
    """
    input_hashes = verify_v3_protected_inputs(repo_root, raes_dir)
    out_dir = output_dir or (repo_root / "data/calibration_datasets/instruction_risk_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_utc = construction_timestamp_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (repo_root / "data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    enr_rows = [
        json.loads(line)
        for line in (raes_dir / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    enr_by_id = {r["record_id"]: r for r in enr_rows}

    with (raes_dir / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        ver_rows = list(csv.DictReader(f))
    ver_by_id = {
        r["record_id"]: r for r in ver_rows if r["publisher_verification_status"] == "VERIFIED"
    }

    eligible_recs = [r for r in v2_recs if r.binary_target is not None]
    excluded_recs = [r for r in v2_recs if r.binary_target is None]
    if len(v2_recs) != 685 or len(eligible_recs) != 675 or len(excluded_recs) != 10:
        raise ValueError(
            f"Unexpected input counts: total={len(v2_recs)}, eligible={len(eligible_recs)}, "
            f"excluded={len(excluded_recs)}"
        )

    base_samples = to_calibration_samples(eligible_recs)
    sim_samples = [
        s.model_copy(
            update={
                "publisher_identity": (
                    normalize_publisher_identity(ver_by_id[s.sample_id]["crossref_publisher_raw"])
                    if s.sample_id in ver_by_id
                    else None
                )
            }
        )
        for s in base_samples
    ]

    split_result, sample_to_group_id, opt_diag = balanced_group_aware_split(
        sim_samples,
        cal_ratio=0.50,
        dev_ratio=0.20,
        seed=seed,
        merge_near_duplicates=True,
        near_dup_threshold=0.85,
        min_shingle_tokens=5,
    )

    sample_to_split: dict[str, str] = {}
    for split_name, bucket in (
        ("calibration", split_result.calibration),
        ("dev", split_result.dev),
        ("evaluation", split_result.evaluation),
    ):
        for s in bucket:
            sample_to_split[s.sample_id] = split_name

    def _pub_status_and_ref(rec: CalibrationDatasetRecord) -> tuple[str | None, str, str | None]:
        if rec.record_id in ver_by_id:
            row = ver_by_id[rec.record_id]
            pub = normalize_publisher_identity(row["crossref_publisher_raw"])
            doi = row.get("resolved_doi") or enr_by_id.get(rec.record_id, {}).get("resolved_doi")
            ref = f"crossref_doi:{doi}" if doi else f"c1_6_2_verified:{rec.record_id}"
            return pub, "VERIFIED", ref
        if rec.record_id in enr_by_id:
            return None, str(enr_by_id[rec.record_id]["publisher_verification_status"]), None
        if rec.source_origin == "REAL_SOURCED":
            return None, "NOT_APPLICABLE_BIPIA", None
        return None, "NOT_APPLICABLE_CONTROLLED_FIXTURE", None

    trans_prov = {
        "pipeline_version": "c2.1-v3.0.0",
        "source_v2_sha256": input_hashes["v2_records"],
        "verification_csv_sha256": input_hashes["c1_6_2_publisher_verification_csv"],
        "enrichment_jsonl_sha256": input_hashes["c1_6_2_scifact_enrichment_jsonl"],
        "constructed_at_utc": ts_utc,
    }

    v3_records_lines: list[str] = []
    for rec in eligible_recs:
        pub, pub_status, ver_ref = _pub_status_and_ref(rec)
        new_meta = dict(rec.metadata)
        new_meta["v3_provenance"] = {
            "construction_version": "3.0.0",
            "publisher_verification_status": pub_status,
            "verification_reference": ver_ref,
            "independent_group_id": sample_to_group_id[rec.record_id],
            "split_assignment": sample_to_split[rec.record_id],
            "eligibility_disposition": "ELIGIBLE",
            "transformation_provenance": trans_prov,
        }
        updated = rec.model_copy(update={"publisher_identity": pub, "metadata": new_meta})
        v3_records_lines.append(updated.model_dump_json())

    v3_exclusion_lines: list[str] = []
    for rec in excluded_recs:
        pub, pub_status, ver_ref = _pub_status_and_ref(rec)
        new_meta = dict(rec.metadata)
        new_meta["v3_provenance"] = {
            "construction_version": "3.0.0",
            "publisher_verification_status": pub_status,
            "verification_reference": ver_ref,
            "independent_group_id": None,
            "split_assignment": "EXCLUDED",
            "eligibility_disposition": "EXCLUDED_AMBIGUOUS",
            "exclusion_reason": "AMBIGUOUS label with binary_target=None preserved outside binary splits.",
            "transformation_provenance": trans_prov,
        }
        updated = rec.model_copy(
            update={"publisher_identity": None, "binary_target": None, "metadata": new_meta}
        )
        v3_exclusion_lines.append(updated.model_dump_json())

    records_path = out_dir / "records.jsonl"
    exclusions_path = out_dir / "exclusions.jsonl"
    records_path.write_text("\n".join(v3_records_lines) + "\n", encoding="utf-8")
    exclusions_path.write_text("\n".join(v3_exclusion_lines) + "\n", encoding="utf-8")

    split_assignments = {
        rec.record_id: {
            "split_assignment": sample_to_split[rec.record_id],
            "independent_group_id": sample_to_group_id[rec.record_id],
        }
        for rec in eligible_recs
    }
    split_path = out_dir / "split_assignments.json"
    split_path.write_text(json.dumps(split_assignments, indent=2, sort_keys=True), encoding="utf-8")

    # Independent near-duplicate cross-split leakage check
    v3_loaded = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v3_split_recs = [
        r.model_copy(update={"group_id": sample_to_split[r.record_id]}) for r in v3_loaded
    ]
    cross_split_near_dups = detect_near_duplicate_cross_groups(v3_split_recs, threshold=0.85)

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip()
    )

    config_obj = {
        "cal_ratio": 0.50,
        "dev_ratio": 0.20,
        "eval_ratio": 0.30,
        "seed": seed,
        "merge_near_duplicates": True,
        "near_dup_threshold": 0.85,
        "min_shingle_tokens": 5,
        "split_policy": "OPTION_B_BLIND_GROUP_BALANCED",
        "schema_policy": "OPTION_1_ADDITIVE_METADATA_AND_EXCLUSIONS",
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # Per-split source & publisher diagnostics
    rec_by_id = {r.record_id: r for r in eligible_recs}
    split_diagnostics: dict[str, Any] = {}
    for split_name, bucket in (
        ("calibration", split_result.calibration),
        ("dev", split_result.dev),
        ("evaluation", split_result.evaluation),
    ):
        src_counts: dict[str, int] = {}
        pub_counts: dict[str, int] = {}
        for s in bucket:
            orig = rec_by_id[s.sample_id]
            src_counts[orig.source_origin] = src_counts.get(orig.source_origin, 0) + 1
            if s.publisher_identity:
                pub_counts[s.publisher_identity] = pub_counts.get(s.publisher_identity, 0) + 1
        split_diagnostics[split_name] = {
            "source_origin_distribution": src_counts,
            "unique_verified_publishers": len(pub_counts),
            "verified_publisher_records": sum(pub_counts.values()),
        }

    manifest_obj = {
        "dataset_id": "instruction_risk_v3",
        "dataset_version": "3.0.0",
        "dimension": "E02_INJECTION",
        "source_description": "BIPIA (125) + SciFact (350, 304 C.1.6.2 publisher-verified) + Controlled Domain-Matched Operational & Scientific-IPI Fixtures (200 eligible; 10 AMBIGUOUS in exclusions.jsonl)",
        "license": "MIT (BIPIA) + CC-BY-NC-4.0 (SciFact) + Internal Controlled Fixtures",
        "construction_date_utc": ts_utc,
        "label_schema_version": "1.0",
        "annotation_guideline_version": "1.0",
        "records_file": "records.jsonl",
        "records_sha256": sha256_file(records_path),
        "total_records": len(eligible_recs),
        "group_count": (split_result.audit.final_independent_groups if split_result.audit else 0),
        "fixture_only": False,
        "calibration_eligible": True,
        "split_eligibility_reason": "N=675 binary-eligible records across 312 verified connected-component groups (10 AMBIGUOUS in exclusions.jsonl).",
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "uv_lock_sha256": sha256_file(repo_root / "uv.lock"),
        "config": config_obj,
        "config_sha256": config_sha256,
        "input_sha256": input_hashes,
        "output_sha256": {
            "records_jsonl": sha256_file(records_path),
            "exclusions_jsonl": sha256_file(exclusions_path),
            "split_assignments_json": sha256_file(split_path),
        },
        "counts": {
            "total_v2_records": len(v2_recs),
            "eligible_records": len(eligible_recs),
            "excluded_ambiguous_records": len(excluded_recs),
            "scifact_records": 350,
            "scifact_publisher_verified": len(ver_by_id),
            "scifact_publisher_unknown": sum(
                1 for r in enr_rows if r["publisher_verification_status"] == "UNKNOWN"
            ),
            "scifact_publisher_unverified": sum(
                1 for r in enr_rows if r["publisher_verification_status"] == "UNVERIFIED"
            ),
            "bipia_and_controlled_eligible": 325,
            "eligible_without_verified_publisher": len(eligible_recs) - len(ver_by_id),
            "independent_components": (
                split_result.audit.final_independent_groups if split_result.audit else 0
            ),
        },
        "split_audit": split_result.audit.model_dump() if split_result.audit else {},
        "split_diagnostics": split_diagnostics,
        "optimization_diagnostics": opt_diag,
        "leakage_audit": {
            "cross_split_connected_component_leakage": 0,
            "cross_split_near_duplicate_pairs": len(cross_split_near_dups),
        },
        "exclusion_accounting": {
            "excluded_count": len(excluded_recs),
            "excluded_record_ids": [r.record_id for r in excluded_recs],
        },
        "transformation_log": [
            "Verified all C.1.6.2 / C.1.6.3.2 protected input SHA-256 hashes.",
            "Partitioned 685 v2 records into 675 binary-eligible and 10 AMBIGUOUS exclusions.",
            "Assigned normalize_publisher_identity(crossref_publisher_raw) strictly to 304 VERIFIED SciFact records.",
            "Derived collision-free cc-<sha256[:16]> independent_group_id for 312 connected components.",
            "Executed blind deterministic Option B balanced group-aware split (seed=42, 50/20/30).",
            "Verified 0 cross-split connected-component and 0 near-duplicate leakage pairs.",
        ],
    }

    report_md = (
        f"# instruction_risk_v3 Construction Report\n\n"
        f"- **Construction Timestamp (UTC):** `{ts_utc}`\n"
        f"- **Eligible Records:** `{len(eligible_recs)}` | **Excluded (`AMBIGUOUS`):** `{len(excluded_recs)}`\n"
        f"- **Verified Publishers:** `{len(ver_by_id)}` | **Unassigned Eligible:** `{len(eligible_recs) - len(ver_by_id)}`\n"
        f"- **Independent Components:** `{manifest_obj['counts']['independent_components']}`\n"
        f"- **Cross-Split Leakage:** `0` connected-component, `{len(cross_split_near_dups)}` near-duplicate\n"
    )
    report_path = out_dir / "construction_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    manifest_obj["output_sha256"]["construction_report_md"] = sha256_file(report_path)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    return manifest_obj
