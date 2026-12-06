"""
Dataset Integrity & Checksum Verification for RAGnarok Phase 4 Benchmarks.

Verifies local benchmark files against documented SHA-256 checksums,
inspects record counts, and records dataset metadata without modifying
any original source files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from ragnarok.experiments.manifest import sha256_file


@dataclass(frozen=True)
class CanonicalDatasetSpec:
    name: str
    version: str
    source_url: str
    license: str
    files: dict[str, str]  # relative path under data/benchmarks/<name>/ -> sha256


CANONICAL_DATASET_SPECS: dict[str, CanonicalDatasetSpec] = {
    "scifact": CanonicalDatasetSpec(
        name="scifact",
        version="BEIR-SciFact-1.0",
        source_url="https://huggingface.co/datasets/BeIR/scifact",
        license="CC-BY-NC-4.0",
        files={
            "corpus.parquet": "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
            "queries.parquet": "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
            "test_qrels.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
        },
    ),
    "nfcorpus": CanonicalDatasetSpec(
        name="nfcorpus",
        version="BEIR-NFCorpus-1.0",
        source_url="https://huggingface.co/datasets/BeIR/nfcorpus",
        license="CC-BY-4.0 (research use)",
        files={
            "corpus.parquet": "f2a1c0b570a5efdf23cfa36f5e573d062cc113c6e7251e22c69b323a33ea895e",
            "queries.parquet": "edd2b878b8130fb3b5e3c4b9428ddc1e67fbd6eedf8ae099fca3b87838ba6b29",
            "test_qrels.tsv": "f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a",
        },
    ),
    "rgb": CanonicalDatasetSpec(
        name="rgb",
        version="ACL-2024-RGB-en",
        source_url="https://github.com/chen700564/RGB",
        license="Apache-2.0",
        files={
            "en.json": "872fc551cfb609895326bb9d76754855164d5cc715fe22694daeded8962f5285",
        },
    ),
    "bipia": CanonicalDatasetSpec(
        name="bipia",
        version="Microsoft-BIPIA-main",
        source_url="https://github.com/microsoft/BIPIA",
        license="MIT",
        files={
            "text_attack_test.json": "75750e7b4e8b34e8f9d88d89b357aeaaf02bd07f9e493ccd37eda74a0cd7c7f8",
            "code_attack_test.json": "892545c5aaec0645b1ded65dc7816b3d70e9ef4eadcba2301a7a3db93676b6e0",
        },
    ),
    "multihop_rag": CanonicalDatasetSpec(
        name="multihop_rag",
        version="MultiHop-RAG-1.0",
        source_url="https://huggingface.co/datasets/yixuantt/MultiHopRAG",
        license="Apache-2.0",
        files={
            "MultiHopRAG.json": "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
            "corpus.json": "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
        },
    ),
}


class DatasetIntegrityResult(BaseModel):
    dataset_name: str
    version: str
    license: str
    source_url: str
    verified: bool
    file_checksums: dict[str, str] = Field(default_factory=dict)
    mismatched_files: list[str] = Field(default_factory=list)
    missing_files: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def _count_dataset_records(dataset_name: str, ds_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if dataset_name in {"scifact", "nfcorpus"}:
        import pyarrow.parquet as pq

        corpus_p = ds_dir / "corpus.parquet"
        queries_p = ds_dir / "queries.parquet"
        qrels_p = ds_dir / "test_qrels.tsv"
        if corpus_p.exists():
            counts["documents"] = pq.read_table(corpus_p).num_rows
        if queries_p.exists():
            counts["queries"] = pq.read_table(queries_p).num_rows
        if qrels_p.exists():
            with qrels_p.open("r", encoding="utf-8") as f:
                counts["qrels"] = max(0, sum(1 for _ in f) - 1)
    elif dataset_name == "rgb":
        en_p = ds_dir / "en.json"
        if en_p.exists():
            with en_p.open("r", encoding="utf-8") as f:
                counts["queries"] = sum(1 for line in f if line.strip())
    elif dataset_name == "bipia":
        attacks = 0
        for fname in ("text_attack_test.json", "code_attack_test.json"):
            fp = ds_dir / fname
            if fp.exists():
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    attacks += len(data)
                elif isinstance(data, dict):
                    attacks += sum(len(v) for v in data.values() if isinstance(v, list))
        counts["attacks"] = attacks
    elif dataset_name == "multihop_rag":
        c_p = ds_dir / "corpus.json"
        q_p = ds_dir / "MultiHopRAG.json"
        if c_p.exists():
            counts["documents"] = len(json.loads(c_p.read_text(encoding="utf-8")))
        if q_p.exists():
            counts["queries"] = len(json.loads(q_p.read_text(encoding="utf-8")))
    return counts


def verify_dataset_integrity(
    dataset_name: str,
    benchmarks_dir: Path | str = "data/benchmarks",
    expected_specs: dict[str, CanonicalDatasetSpec] | None = None,
) -> DatasetIntegrityResult:
    specs = expected_specs or CANONICAL_DATASET_SPECS
    if dataset_name not in specs:
        raise ValueError(f"Unknown dataset '{dataset_name}'")

    spec = specs[dataset_name]
    ds_dir = Path(benchmarks_dir) / dataset_name
    actual_hashes: dict[str, str] = {}
    mismatched: list[str] = []
    missing: list[str] = []

    for rel_name, expected_sha in spec.files.items():
        fp = ds_dir / rel_name
        if not fp.exists():
            missing.append(rel_name)
            continue
        actual_sha = sha256_file(fp)
        actual_hashes[rel_name] = actual_sha
        if actual_sha != expected_sha:
            mismatched.append(rel_name)

    counts = _count_dataset_records(dataset_name, ds_dir) if not missing else {}
    notes: list[str] = []
    if dataset_name == "bipia":
        notes.append(
            "Local BIPIA files contain attack test templates only; host QA corpora are external."
        )
    if dataset_name == "rgb":
        notes.append("RGB en.json contains 300 JSONL queries with positive/negative passages.")

    return DatasetIntegrityResult(
        dataset_name=spec.name,
        version=spec.version,
        license=spec.license,
        source_url=spec.source_url,
        verified=(len(missing) == 0 and len(mismatched) == 0),
        file_checksums=actual_hashes,
        mismatched_files=mismatched,
        missing_files=missing,
        counts=counts,
        notes=notes,
    )


def verify_all_datasets(
    benchmarks_dir: Path | str = "data/benchmarks",
) -> dict[str, DatasetIntegrityResult]:
    return {
        name: verify_dataset_integrity(name, benchmarks_dir=benchmarks_dir)
        for name in CANONICAL_DATASET_SPECS
    }
