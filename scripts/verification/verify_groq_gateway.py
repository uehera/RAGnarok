#!/usr/bin/env python3
"""
Part A — Groq Credential & Universal Generation Gateway Verification.

Enforces strict quota & isolation rules:
- Primary model only: groq/qwen/qwen3.8-27b (fallback traversal disabled).
- Zero automatic retries (litellm.num_retries = 0 + single-shot client guard).
- Max 1 provider request, max_tokens=300 (combined <= 2,000 tokens).
- Executes through UniversalGenerationGateway.execute_async() using 1 SciFact
  query & compact context from the isolated Stage B1 workspace.
- Persists immutable manifest, DuckDB experiment_snapshots, and API usage ledger.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import litellm
from dotenv import load_dotenv

from ragnarok.context.contract import ExpandedParentContext
from ragnarok.context.formatter import assemble_context_payload
from ragnarok.core.config import load_config
from ragnarok.evidence import EvidenceRegistry
from ragnarok.experiments import (
    ArtifactsInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExperimentManifest,
    ExperimentManifestWriter,
    LLMTelemetryInfo,
    ModelsAndPromptsInfo,
    TimestampsInfo,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    generate_experiment_id,
    verify_dataset_integrity,
)
from ragnarok.experiments.manifest import sha256_text
from ragnarok.gateway import GenerationGatewayRequest, UniversalGenerationGateway
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository

DAILY_REQUEST_BUDGET = 100
DAILY_TOKEN_BUDGET = 50000


class SingleShotVerificationClient:
    """Strict 1-request, 0-retry wrapper around DefaultLiteLLMStreamingClient."""

    def __init__(self) -> None:
        self.call_count = 0
        self.usage_prompt_tokens: int | None = None
        self.usage_completion_tokens: int | None = None
        self.usage_total_tokens: int | None = None

    async def stream_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 300,
        timeout_seconds: float = 15.0,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        if self.call_count >= 1:
            raise RuntimeError("Verification budget exceeded: max 1 provider request allowed.")
        self.call_count += 1
        litellm.suppress_debug_info = True
        litellm.set_verbose = False  # pyright: ignore[reportPrivateImportUsage]

        response = await litellm.acompletion(
            model=model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_seconds,
            num_retries=0,
            **kwargs,
        )
        async for chunk in cast(Any, response):
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                self.usage_prompt_tokens = getattr(usage, "prompt_tokens", None)
                self.usage_completion_tokens = getattr(usage, "completion_tokens", None)
                self.usage_total_tokens = getattr(usage, "total_tokens", None)
            if hasattr(chunk, "choices") and chunk.choices:
                delta = getattr(chunk.choices[0], "delta", None)
                if delta:
                    content = getattr(delta, "content", None)
                    if content:
                        yield content


def _append_usage_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


async def main() -> None:
    load_dotenv(override=True)
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing or empty after load_dotenv(override=True).")

    # Disable LiteLLM global retries
    litellm.num_retries = 0

    # Verification-only in-memory config (does not mutate config.toml)
    app_config = load_config()
    app_config = app_config.model_copy(
        update={
            "generation": app_config.generation.model_copy(
                update={
                    "max_tokens": 300,
                    "fallbacks": app_config.generation.fallbacks.model_copy(
                        update={"enabled": False, "models": []}
                    ),
                }
            ),
            "guardrails": app_config.guardrails.model_copy(
                update={"enable_grounding_check": False}
            ),
        }
    )

    ds_check = verify_dataset_integrity("scifact", "data/benchmarks")
    if not ds_check.verified:
        raise RuntimeError(f"SciFact checksum verification failed: {ds_check}")

    workspace_db = Path("data/experiments/stage_b1_workspace/smoke_test.duckdb")
    if not workspace_db.exists():
        raise FileNotFoundError(f"Stage B1 workspace DB not found: {workspace_db}")

    exp_id = generate_experiment_id("scifact", "GROQ_GATEWAY_VERIFY")
    ledger_path = Path("data/experiments/groq_api_usage_ledger.jsonl")

    with DatabasePool(db_path=str(workspace_db)) as pool:
        registry = EvidenceRegistry(pool)
        repo = RelationalRepository(pool)
        writer = ExperimentManifestWriter(experiments_dir="data/experiments", db_pool=pool)

        # Pick 1 compact verified parent chunk from the existing Stage B1 workspace
        docs = repo.list_all_documents()
        if not docs:
            raise RuntimeError("No documents found in Stage B1 workspace DB.")
        target_doc = docs[0]
        parents = repo.get_parent_chunks(target_doc.document_id)
        if not parents:
            raise RuntimeError(f"No parent chunks found for document {target_doc.document_id}")
        p = parents[0]
        # Note: use original content if under 1200 chars so EvidenceRegistry hash matches!
        if len(p.content) > 1200:
            # Find a shorter parent in workspace so EvidenceRegistry exact-version hash matches 100%
            for d in docs:
                cand_parents = repo.get_parent_chunks(d.document_id)
                if cand_parents and len(cand_parents[0].content) <= 1500:
                    target_doc = d
                    p = cand_parents[0]
                    break

        exp_parent = ExpandedParentContext(
            parent_chunk_id=p.parent_chunk_id,
            document_id=p.document_id,
            filename=target_doc.filename,
            parent_index=p.parent_index,
            heading_path=p.heading_path,
            content=p.content,
            best_child_rank=1,
        )
        payload = assemble_context_payload(
            selected_parents=[exp_parent],
            omitted_parents=[],
            max_tokens_budget=1500,
        )
        bundle = UniversalGenerationGateway.build_bundle_from_context(payload)
        query = f"Summarize the key finding in {target_doc.filename} in 2 sentences with citation."

        manifest = ExperimentManifest(
            experiment_id=exp_id,
            research_question="PILOT",
            configuration_id="GROQ_GATEWAY_VERIFY",
            status="RUNNING",
            timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
            code_and_config=collect_code_and_config_info(Path("."), app_config),
            hardware_environment=collect_hardware_environment_info(),
            dataset_manifest=DatasetManifestInfo(
                name="scifact",
                version="BEIR-SciFact-1.0",
                source_url="https://huggingface.co/datasets/BeIR/scifact",
                license="CC-BY-NC-4.0",
                download_timestamp_utc="2026-11-21T17:54:00Z",
                checksum_sha256=ds_check.file_checksums["corpus.parquet"],
                split="test",
                counts=DatasetCounts(documents=1, queries=1, qrels=0),
            ),
            models_and_prompts=ModelsAndPromptsInfo(
                embedding_model=app_config.embedding.model,
                reranker_model=app_config.reranking.model,
                generation_provider="groq",
                generation_model=app_config.generation.model,
                generation_params={
                    "temperature": app_config.generation.temperature,
                    "max_tokens": 300,
                },
                prompt_template_sha256=sha256_text("grounded_rag_prompt_v1"),
                calibration_version="none",
                random_seed=42,
            ),
            artifacts=ArtifactsInfo(
                raw_predictions_path=f"data/experiments/{exp_id}/predictions.jsonl",
                logs_path=f"data/experiments/{exp_id}/events.jsonl",
            ),
        )
        writer.start_run(manifest)

        client = SingleShotVerificationClient()
        gateway = UniversalGenerationGateway.from_config(
            config=app_config,
            client=client,
            evidence_registry=registry,
        )

        status_str = "PASS"
        error_detail: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        model_used = app_config.generation.model
        fallback_used = False
        answer_text = ""
        citations_count = 0

        try:
            result = await gateway.execute_async(
                GenerationGatewayRequest(
                    query=query,
                    mode="grounded_rag",
                    evidence_bundle=bundle,
                    stream=False,
                    render_live=False,
                )
            )
            prompt_tokens = (
                client.usage_prompt_tokens
                if client.usage_prompt_tokens is not None
                else (result.response.token_usage.prompt_tokens or 0)
            )
            completion_tokens = (
                client.usage_completion_tokens
                if client.usage_completion_tokens is not None
                else (result.response.token_usage.completion_tokens or 0)
            )
            total_tokens = (
                client.usage_total_tokens
                if client.usage_total_tokens is not None
                else (prompt_tokens + completion_tokens)
            )
            model_used = result.response.model_used
            fallback_used = result.response.fallback_triggered
            answer_text = result.response.answer
            citations_count = len(result.response.citations)

            if total_tokens > 2000:
                raise RuntimeError(f"Combined token budget exceeded: {total_tokens} > 2000")
            if fallback_used:
                raise RuntimeError(
                    "Unexpected fallback invocation during single-model verification."
                )

            pred_path = Path("data/experiments") / exp_id / "predictions.jsonl"
            pred_path.write_text(
                json.dumps(
                    {
                        "query": query,
                        "model_used": model_used,
                        "answer": answer_text,
                        "citations_count": citations_count,
                        "verified_item_count": result.verified_item_count,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            telemetry = LLMTelemetryInfo(
                total_calls=client.call_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                retries=0,
                fallbacks=0,
                api_errors=0,
            )
            metrics = {
                "verification_only": True,
                "verified_item_count": result.verified_item_count,
                "admitted_all": result.admitted_all,
                "version_valid_all": result.version_valid_all,
                "citations_count": citations_count,
                "answer_length_chars": len(answer_text),
                "total_tokens": total_tokens,
                "ttft_ms": round(result.response.latency_metrics.ttft_ms, 2),
                "total_duration_ms": round(result.response.latency_metrics.total_duration_ms, 2),
            }
            final_manifest = writer.complete_run(manifest, metrics=metrics, llm_telemetry=telemetry)
        except Exception as exc:
            status_str = "FAIL"
            error_detail = f"{type(exc).__name__}: {exc}"
            telemetry = LLMTelemetryInfo(
                total_calls=client.call_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                retries=0,
                fallbacks=0,
                api_errors=1,
            )
            final_manifest = writer.fail_run(
                manifest,
                error=exc,
                partial_metrics={"verification_only": True},
                llm_telemetry=telemetry,
            )

        ledger_entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "experiment_id": exp_id,
            "model_identifier": model_used,
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "request_count": client.call_count,
            "provider_response_status": status_str,
            "retry_count": 0,
            "fallback_count": 1 if fallback_used else 0,
            "remaining_daily_requests": DAILY_REQUEST_BUDGET - client.call_count,
            "remaining_daily_tokens": DAILY_TOKEN_BUDGET - total_tokens,
            "error": error_detail,
        }
        _append_usage_ledger(ledger_path, ledger_entry)

        print(
            json.dumps(
                {
                    "status": status_str,
                    "experiment_id": exp_id,
                    "manifest_path": str(final_manifest),
                    "ledger_path": str(ledger_path),
                    "ledger_entry": ledger_entry,
                    "answer_preview": answer_text[:240],
                    "citations_count": citations_count,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
