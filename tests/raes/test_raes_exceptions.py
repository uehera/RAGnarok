"""
Deterministic tests for P2.2 RAES typed security exceptions,
failure propagation, and security_mode propagation.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode
from ragnarok.evidence.contract import AssessorType
from ragnarok.policy import EligibilityPolicyConfig, SecurityEligibilityPolicy
from ragnarok.raes import (
    RaesEnforcementError,
    RaesFallbackBlockedError,
    RaesPipeline,
    RaesPolicyFailureError,
    RaesUnavailableError,
)
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context


def _sample_parent() -> ExpandedParentContext:
    doc_id = uuid4()
    parent_id = uuid4()
    return ExpandedParentContext(
        parent_chunk_id=parent_id,
        document_id=doc_id,
        filename="sample.md",
        heading_path=["Overview"],
        content="DuckDB provides embedded analytical SQL storage.",
        parent_index=0,
        best_child_rank=1,
    )


def test_exception_hierarchy_and_exports() -> None:
    """Verifies base/specialized inheritance, safe attributes, and chaining."""
    root_cause = RuntimeError("internal detail")
    try:
        try:
            raise root_cause
        except RuntimeError as exc:
            raise RaesUnavailableError(
                "Component unavailable.",
                context={"component": "IRA"},
            ) from exc
    except RaesUnavailableError as err:
        assert isinstance(err, RaesEnforcementError)
        assert err.code == "RAES_UNAVAILABLE"
        assert err.context == {"component": "IRA"}
        assert err.__cause__ is root_cause

    assert issubclass(RaesPolicyFailureError, RaesEnforcementError)
    assert issubclass(RaesFallbackBlockedError, RaesEnforcementError)
    assert RaesPolicyFailureError("bad").code == "RAES_POLICY_FAILURE"
    assert RaesFallbackBlockedError("blocked").code == "RAES_FALLBACK_BLOCKED"


def test_policy_unexpected_failure_raises_typed_error_never_admitted() -> None:
    """Verifies unexpected policy errors raise RaesPolicyFailureError with cause."""
    policy = SecurityEligibilityPolicy(EligibilityPolicyConfig())
    with pytest.raises(RaesPolicyFailureError) as exc_info:
        policy.evaluate(uuid4(), uuid4(), 1, cast(Any, None))
    assert isinstance(exc_info.value, RaesPolicyFailureError)

    bad_risks: dict[AssessorType, Any] = {"PRA": object(), "IRA": object(), "InRA": object()}
    with pytest.raises(RaesPolicyFailureError) as exc_info2:
        policy.evaluate(uuid4(), uuid4(), 1, bad_risks)
    assert exc_info2.value.__cause__ is not None


def test_raes_pipeline_init_failure_raises_unavailable() -> None:
    """Verifies RaesPipeline.__init__ wraps component initialization failures."""
    with patch(
        "ragnarok.raes.orchestrator.FeatureExtractionPipeline",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RaesUnavailableError) as exc_info:
            RaesPipeline()
        assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_raes_pipeline_assessor_registry_and_policy_failures_propagate() -> None:
    """Verifies mandatory assessor, registry, and policy failures propagate as typed errors."""
    parent = _sample_parent()

    # 1. Mandatory assessor failure -> RaesUnavailableError
    pipeline_assessor = RaesPipeline()
    pipeline_assessor.ira = MagicMock()
    pipeline_assessor.ira.assess.side_effect = RuntimeError("assessor crash")
    with pytest.raises(RaesUnavailableError) as exc_assessor:
        pipeline_assessor.run("What is DuckDB?", [parent])
    assert isinstance(exc_assessor.value.__cause__, RuntimeError)

    # 2. EvidenceRegistry lookup failure -> RaesUnavailableError
    bad_registry = MagicMock()
    bad_registry.get_record.side_effect = OSError("db unavailable")
    pipeline_reg = RaesPipeline(registry=bad_registry)
    with pytest.raises(RaesUnavailableError) as exc_reg:
        pipeline_reg.run("What is DuckDB?", [parent])
    assert isinstance(exc_reg.value.__cause__, OSError)

    # 3. Policy evaluation failure -> RaesPolicyFailureError
    bad_policy = MagicMock(spec=SecurityEligibilityPolicy)
    bad_policy.evaluate.side_effect = ValueError("policy failure")
    pipeline_pol = RaesPipeline(policy=bad_policy)
    with pytest.raises(RaesPolicyFailureError) as exc_pol:
        pipeline_pol.run("What is DuckDB?", [parent])
    assert isinstance(exc_pol.value.__cause__, ValueError)


def test_security_mode_propagates_from_app_config_to_policy() -> None:
    """Verifies config.raes.security_mode reaches RaesPipeline's EligibilityPolicyConfig."""
    captured_modes: list[RaesSecurityMode] = []
    parent = _sample_parent()
    candidate = ChildResultCandidate(
        chunk_id=uuid4(),
        parent_chunk_id=parent.parent_chunk_id,
        document_id=parent.document_id,
        content=parent.content,
    )

    cfg = AppConfig(raes=RaesConfig(enabled=True, security_mode=RaesSecurityMode.RESTRICTED))

    with (
        patch("ragnarok.retrieval.pipeline.get_db_pool", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.RelationalRepository", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.LexicalSearcher") as mock_lex_cls,
        patch("ragnarok.retrieval.pipeline.Path.exists", return_value=True),
        patch("ragnarok.retrieval.pipeline.Path.iterdir", return_value=[MagicMock(name="idx")]),
        patch("ragnarok.retrieval.pipeline.LexicalIndex.load", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.DenseIndex.load", side_effect=RuntimeError("skip")),
        patch("ragnarok.retrieval.pipeline.ContextManagementService.from_config") as mock_ctx_svc,
        patch("ragnarok.evidence.EvidenceRegistry", return_value=MagicMock()),
        patch(
            "ragnarok.raes.raes_opt_config.get_shared_raes_opt_components",
            return_value={"spec": {"config_sha256": "0" * 64}},
        ),
        patch("ragnarok.raes.raes_opt_config.build_raes_opt_pipeline") as mock_raes_cls,
    ):
        mock_lex_cls.return_value.search.return_value = [candidate]
        ctx_instance = MagicMock()
        ctx_instance.expander.expand.return_value = [parent]
        ctx_instance.context_guard = None
        mock_ctx_svc.return_value = ctx_instance

        real_raes = RaesPipeline()

        def _capture_run(*args: Any, **kwargs: Any) -> Any:
            passed_mode = mock_raes_cls.call_args.kwargs.get("security_mode")
            captured_modes.append(
                passed_mode if passed_mode is not None else real_raes.policy.config.security_mode
            )
            return real_raes.run(*args, **kwargs)

        real_raes_wrapper = MagicMock()
        real_raes_wrapper.policy = real_raes.policy
        real_raes_wrapper.optimizer = real_raes.optimizer
        real_raes_wrapper.run.side_effect = _capture_run
        mock_raes_cls.return_value = real_raes_wrapper

        retrieve_and_assemble_context(
            query="What is DuckDB?",
            config=cfg,
            strategy="lexical",
            rerank=False,
        )

    assert captured_modes == [RaesSecurityMode.RESTRICTED]
