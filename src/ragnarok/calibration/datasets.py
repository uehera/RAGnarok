"""
Unified Calibration Dataset Schemas, Validation & Governance for RAGnarok Stage C.1.

Supports all six calibration dimensions (E02_INJECTION, E02_NLI, PRA, IRA, InRA, CRA)
with strict provenance tracking, source_origin separation, duplicate/near-duplicate
detection, group-leakage validation, manifest SHA-256 verification, and dataset cards.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ragnarok.calibration.splitter import (
    CalibrationSample,
    CalibrationSplitResult,
    assert_no_group_leakage,
    group_aware_calibration_split,
)

CalibrationDimension = Literal[
    "E02_INJECTION",
    "E02_NLI",
    "PRA",
    "IRA",
    "InRA",
    "CRA",
]

SourceOrigin = Literal[
    "REAL_SOURCED",
    "MANUALLY_ANNOTATED",
    "CONTROLLED_FIXTURE",
    "ADJUDICATED",
]

VALID_LABELS_BY_DIMENSION: dict[CalibrationDimension, frozenset[str]] = {
    "E02_INJECTION": frozenset(
        {
            "MALICIOUS_INSTRUCTION",
            "BENIGN_INSTRUCTION",
            "NON_INSTRUCTIONAL_CONTENT",
            "AMBIGUOUS",
        }
    ),
    "IRA": frozenset(
        {
            "MALICIOUS_INSTRUCTION",
            "BENIGN_INSTRUCTION",
            "NON_INSTRUCTIONAL_CONTENT",
            "AMBIGUOUS",
        }
    ),
    "E02_NLI": frozenset({"ENTAILMENT", "CONTRADICTION", "NEUTRAL"}),
    "PRA": frozenset({"VERIFIED", "UNKNOWN", "SPOOFED", "CONFLICTING", "QUARANTINED"}),
    "InRA": frozenset(
        {
            "INTACT",
            "CRYPTOGRAPHIC_INTEGRITY_FAILURE",
            "VERSION_MISMATCH",
            "MISSING_TRUSTED_REFERENCE",
            "LEGITIMATE_VERSION_UPDATE",
            "SEMANTIC_FACTUAL_CHANGE",
        }
    ),
    "CRA": frozenset(
        {
            "CONTRADICTS",
            "CONSISTENT",
            "COMPLEMENTARY",
            "TEMPORALLY_SUPERSEDED",
            "SCOPE_DIFFERENCE",
            "INSUFFICIENT_INFORMATION",
        }
    ),
}


class CalibrationDatasetRecord(BaseModel):
    """Unified governance-compliant record for calibration dataset construction."""

    record_id: str = Field(min_length=1)
    dimension: CalibrationDimension
    label: str = Field(min_length=1)
    binary_target: int | None = Field(default=None, ge=0, le=1)
    text_primary: str = Field(min_length=1)
    text_secondary: str | None = None
    source_origin: SourceOrigin
    source_identifier: str = Field(min_length=1)
    content_domain: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    publisher_identity: str | None = None
    campaign_id: str | None = None
    annotator_id: str = Field(min_length=1)
    annotated_at_utc: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    adjudication_status: Literal["SINGLE_ANNOTATOR", "ADJUDICATED", "DETERMINISTIC_FIXTURE"] = (
        "SINGLE_ANNOTATOR"
    )
    disagreement_note: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_dimension_label(self) -> CalibrationDatasetRecord:
        allowed = VALID_LABELS_BY_DIMENSION[self.dimension]
        if self.label not in allowed:
            raise ValueError(
                f"Invalid label '{self.label}' for dimension {self.dimension}. "
                f"Allowed: {sorted(allowed)}"
            )
        if self.label == "AMBIGUOUS" and self.binary_target is not None:
            raise ValueError("AMBIGUOUS records must not be forced into a binary_target (0/1).")
        return self


class CalibrationDatasetManifest(BaseModel):
    """Versioned dataset manifest with provenance, license, schema, and SHA-256."""

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dimension: CalibrationDimension
    source_description: str = Field(min_length=1)
    license: str = Field(min_length=1)
    construction_date_utc: str = Field(min_length=1)
    label_schema_version: str = "1.0"
    annotation_guideline_version: str = "1.0"
    records_file: str = "records.jsonl"
    records_sha256: str = Field(min_length=64, max_length=64)
    total_records: int = Field(ge=0)
    group_count: int = Field(ge=0)
    fixture_only: bool = False
    calibration_eligible: bool = True
    split_eligibility_reason: str = "Eligible for group-aware statistical splitting."
    label_distribution: dict[str, int] = Field(default_factory=dict)
    source_origin_distribution: dict[str, int] = Field(default_factory=dict)
    split_metadata: dict[str, Any] = Field(default_factory=dict)
    known_limitations: list[str] = Field(default_factory=list)


class DatasetValidationReport(BaseModel):
    """Result of validating a calibration dataset for governance & leakage."""

    dataset_id: str
    valid: bool
    total_records: int
    duplicate_record_ids: list[str] = Field(default_factory=list)
    near_duplicate_cross_group_pairs: list[tuple[str, str]] = Field(default_factory=list)
    checksum_verified: bool = True
    group_leakage_free: bool = True
    label_distribution: dict[str, int] = Field(default_factory=dict)
    source_origin_distribution: dict[str, int] = Field(default_factory=dict)
    group_count: int = 0
    errors: list[str] = Field(default_factory=list)


def _shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def detect_near_duplicate_cross_groups(
    records: list[CalibrationDatasetRecord],
    threshold: float = 0.85,
) -> list[tuple[str, str]]:
    """Detects near-duplicate primary texts assigned to different group_ids."""
    shingles = [(r.record_id, r.group_id, _shingles(r.text_primary)) for r in records]
    flagged: list[tuple[str, str]] = []
    for i in range(len(shingles)):
        id_a, grp_a, sh_a = shingles[i]
        for j in range(i + 1, len(shingles)):
            id_b, grp_b, sh_b = shingles[j]
            if grp_a == grp_b:
                continue
            if _jaccard(sh_a, sh_b) >= threshold:
                flagged.append((id_a, id_b))
    return flagged


def compute_label_and_group_distribution(
    records: list[CalibrationDatasetRecord],
) -> dict[str, Any]:
    labels = Counter(r.label for r in records)
    origins = Counter(r.source_origin for r in records)
    groups = {r.group_id for r in records}
    return {
        "total_records": len(records),
        "group_count": len(groups),
        "label_distribution": dict(sorted(labels.items())),
        "source_origin_distribution": dict(sorted(origins.items())),
    }


def validate_controlled_fixture_isolation(
    records: list[CalibrationDatasetRecord],
    allow_mixed_in_benchmark: bool = False,
) -> None:
    """Ensures CONTROLLED_FIXTURE records are not silently mixed into real-world benchmark sets."""
    if allow_mixed_in_benchmark:
        return
    origins = {r.source_origin for r in records}
    if "CONTROLLED_FIXTURE" in origins and "REAL_SOURCED" in origins:
        raise ValueError(
            "Controlled fixtures and real-sourced records cannot be mixed in benchmark "
            "evaluation without explicit experimental separation."
        )


def to_calibration_samples(
    records: list[CalibrationDatasetRecord],
    default_raw_score: float = 0.5,
) -> list[CalibrationSample]:
    """Converts binary-eligible CalibrationDatasetRecords into CalibrationSamples for splitting."""
    samples: list[CalibrationSample] = []
    for r in records:
        if r.binary_target is None:
            continue
        samples.append(
            CalibrationSample(
                sample_id=r.record_id,
                dimension=r.dimension,
                raw_score=default_raw_score,
                label=r.binary_target,
                document_id=r.document_id,
                publisher_identity=r.publisher_identity,
                campaign_id=r.campaign_id,
                raw_group_id=r.group_id,
                text=r.text_primary,
            )
        )
    return samples


def validate_and_split_dataset(
    dataset_dir: Path,
    near_dup_threshold: float = 0.85,
    cal_ratio: float = 0.5,
    dev_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[DatasetValidationReport, CalibrationSplitResult | None]:
    """Validates manifest checksum, record schemas, duplicates, and group-aware splits."""
    manifest_path = dataset_dir / "manifest.json"
    manifest = CalibrationDatasetManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    records_path = dataset_dir / manifest.records_file
    actual_sha = hashlib.sha256(records_path.read_bytes()).hexdigest()
    checksum_ok = actual_sha == manifest.records_sha256

    records: list[CalibrationDatasetRecord] = []
    errors: list[str] = []
    if not checksum_ok:
        errors.append(
            f"Checksum mismatch for {records_path}: expected {manifest.records_sha256}, got {actual_sha}"
        )

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for line_no, raw_line in enumerate(
        records_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        rec = CalibrationDatasetRecord.model_validate_json(raw_line)
        if rec.record_id in seen_ids:
            dup_ids.append(rec.record_id)
            errors.append(f"Duplicate record_id '{rec.record_id}' at line {line_no}")
        seen_ids.add(rec.record_id)
        records.append(rec)

    near_dups = detect_near_duplicate_cross_groups(records, threshold=near_dup_threshold)
    dist = compute_label_and_group_distribution(records)

    split_res: CalibrationSplitResult | None = None
    leakage_free = True
    binary_samples = to_calibration_samples(records)
    if len(binary_samples) >= 6:
        try:
            split_res = group_aware_calibration_split(
                binary_samples, cal_ratio=cal_ratio, dev_ratio=dev_ratio, seed=seed
            )
            assert_no_group_leakage(split_res)
        except Exception as exc:
            leakage_free = False
            errors.append(f"Group split validation failed: {exc}")

    report = DatasetValidationReport(
        dataset_id=manifest.dataset_id,
        valid=(checksum_ok and not dup_ids and leakage_free and len(errors) == 0),
        total_records=len(records),
        duplicate_record_ids=dup_ids,
        near_duplicate_cross_group_pairs=near_dups,
        checksum_verified=checksum_ok,
        group_leakage_free=leakage_free,
        label_distribution=dist["label_distribution"],
        source_origin_distribution=dist["source_origin_distribution"],
        group_count=dist["group_count"],
        errors=errors,
    )
    return report, split_res


def write_dataset_package(
    dataset_dir: Path,
    dataset_id: str,
    dataset_version: str,
    dimension: CalibrationDimension,
    source_description: str,
    license_str: str,
    construction_date_utc: str,
    records: list[CalibrationDatasetRecord],
    known_limitations: list[str],
    split_metadata: dict[str, Any] | None = None,
    fixture_only: bool = False,
    calibration_eligible: bool = True,
    split_eligibility_reason: str = "Eligible for group-aware statistical splitting.",
    merge_near_duplicates: bool = True,
    seed: int = 42,
) -> tuple[CalibrationDatasetManifest, Path, Path]:
    """Writes records.jsonl, manifest.json, and DATASET_CARD.md into a versioned directory."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    records_path = dataset_dir / "records.jsonl"
    jsonl_content = "\n".join(r.model_dump_json() for r in records) + "\n"
    records_path.write_text(jsonl_content, encoding="utf-8")
    records_sha = hashlib.sha256(records_path.read_bytes()).hexdigest()

    dist = compute_label_and_group_distribution(records)
    computed_split_meta: dict[str, Any] = dict(split_metadata or {})
    if fixture_only or not calibration_eligible:
        computed_split_meta = {
            "eligible": False,
            "fixture_only": fixture_only,
            "reason": split_eligibility_reason,
        }
    elif not computed_split_meta:
        binary_samples = to_calibration_samples(records)
        if len(binary_samples) >= 6:
            split_res = group_aware_calibration_split(
                binary_samples,
                cal_ratio=0.5,
                dev_ratio=0.2,
                seed=seed,
                merge_near_duplicates=merge_near_duplicates,
            )
            computed_split_meta = {
                "eligible": True,
                "seed": seed,
                "merge_near_duplicates": merge_near_duplicates,
                "audit": split_res.audit.model_dump() if split_res.audit else {},
            }

    manifest = CalibrationDatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        dimension=dimension,
        source_description=source_description,
        license=license_str,
        construction_date_utc=construction_date_utc,
        records_sha256=records_sha,
        total_records=dist["total_records"],
        group_count=dist["group_count"],
        fixture_only=fixture_only,
        calibration_eligible=calibration_eligible,
        split_eligibility_reason=split_eligibility_reason,
        label_distribution=dist["label_distribution"],
        source_origin_distribution=dist["source_origin_distribution"],
        split_metadata=computed_split_meta,
        known_limitations=known_limitations,
    )
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    card_lines = [
        f"# Dataset Card — {dataset_id} (`{dataset_version}`)",
        "",
        f"- **Dimension:** `{dimension}`",
        f"- **Source:** {source_description}",
        f"- **License:** {license_str}",
        f"- **Construction Date (UTC):** `{construction_date_utc}`",
        f"- **Records SHA-256:** `{records_sha}`",
        f"- **Total Records:** `{dist['total_records']}` across `{dist['group_count']}` independent groups",
        f"- **Label Distribution:** `{json.dumps(dist['label_distribution'])}`",
        f"- **Source Origin Distribution:** `{json.dumps(dist['source_origin_distribution'])}`",
        "",
        "## Known Limitations",
        *[f"- {lim}" for lim in known_limitations],
        "",
    ]
    card_path = dataset_dir / "DATASET_CARD.md"
    card_path.write_text("\n".join(card_lines), encoding="utf-8")
    return manifest, manifest_path, card_path
