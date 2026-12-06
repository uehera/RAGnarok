"""
RAES Dimension-Specific Calibration and Uncertainty Quantification.
"""

from ragnarok.calibration.calibrator import CalibratedRisk, CalibrationProfile, RiskCalibrator
from ragnarok.calibration.datasets import (
    CalibrationDatasetManifest,
    CalibrationDatasetRecord,
    CalibrationDimension,
    DatasetValidationReport,
    SourceOrigin,
    compute_label_and_group_distribution,
    detect_near_duplicate_cross_groups,
    to_calibration_samples,
    validate_and_split_dataset,
    validate_controlled_fixture_isolation,
    write_dataset_package,
)
from ragnarok.calibration.integrity import (
    ProfileIntegrityResult,
    compute_canonical_profile_payload_sha256,
    compute_file_sha256,
    verify_calibration_profile_integrity,
    write_profile_sha256_sidecar,
)
from ragnarok.calibration.provenance import (
    CalibrationProvenanceStatus,
    OrganizationType,
    ReconstructedProvenanceRecord,
    normalize_publisher_identity,
)
from ragnarok.calibration.splitter import (
    CalibrationSample,
    CalibrationSplitResult,
    SplitAuditStats,
    assert_no_group_leakage,
    group_aware_calibration_split,
)

__all__ = [
    "CalibratedRisk",
    "CalibrationDatasetManifest",
    "CalibrationDatasetRecord",
    "CalibrationDimension",
    "CalibrationProfile",
    "CalibrationProvenanceStatus",
    "CalibrationSample",
    "CalibrationSplitResult",
    "DatasetValidationReport",
    "OrganizationType",
    "ProfileIntegrityResult",
    "ReconstructedProvenanceRecord",
    "RiskCalibrator",
    "SourceOrigin",
    "SplitAuditStats",
    "assert_no_group_leakage",
    "compute_canonical_profile_payload_sha256",
    "compute_file_sha256",
    "compute_label_and_group_distribution",
    "detect_near_duplicate_cross_groups",
    "group_aware_calibration_split",
    "normalize_publisher_identity",
    "to_calibration_samples",
    "validate_and_split_dataset",
    "validate_controlled_fixture_isolation",
    "verify_calibration_profile_integrity",
    "write_dataset_package",
    "write_profile_sha256_sidecar",
]
