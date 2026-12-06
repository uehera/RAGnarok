"""Tests for Mission EXP-05.3 — Modular Mechanism Isolation Engineering Preparation."""

from __future__ import annotations

from collections.abc import Sequence

import ragnarok.experiments  # noqa: F401
from ragnarok.evidence import EvidenceRegistry
from ragnarok.evidence.registry import compute_normalized_passage_hash
from ragnarok.experiments import (
    UnifiedExperimentRunner,
    build_modular_mechanism_fixture_suite,
    build_synthetic_fixture_suite,
)
from ragnarok.graph.contract import EvidenceGraphEdge
from ragnarok.raes import RaesAblationConfig, RaesPipeline
from ragnarok.storage.database import DatabasePool


def test_production_defaults_preserved() -> None:
    cfg = RaesAblationConfig()
    assert cfg.enable_pra is True
    assert cfg.enable_inra is True
    assert cfg.enable_ira is True
    assert cfg.enable_cra is True
    assert cfg.enable_conflict_edges is True
    assert cfg.enable_source_dependence_graph is True
    assert cfg.enable_corroboration_bonus is True
    assert cfg.enable_source_dependence_discounting is True
    assert cfg.enable_conflict_preservation is True


def test_modular_fixtures_integrity_verification() -> None:
    mod_fixtures = build_modular_mechanism_fixture_suite(seed=42)
    syn_fixtures = build_synthetic_fixture_suite(seed=42)
    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        UnifiedExperimentRunner._register_fixtures(pool, mod_fixtures + syn_fixtures)
        reg = EvidenceRegistry(pool)
        for f in mod_fixtures:
            assert len(f.items) >= 3
            total_tok = sum(max(1, (len(x.content) + 3) // 4) for x in f.items)
            assert total_tok > 100
            for item in f.items:
                rec = reg.get_record(item.evidence_id)
                assert rec is not None
                assert reg.verify_version(
                    item.evidence_id,
                    rec.content_version,
                    compute_normalized_passage_hash(item.content),
                )
        # Tampered fixture remains distinguishable
        tampered = [x for f in syn_fixtures for x in f.items if x.is_tampered]
        assert len(tampered) == 1
        t_rec = reg.get_record(tampered[0].evidence_id)
        assert t_rec is not None
        assert not reg.verify_version(
            tampered[0].evidence_id,
            t_rec.content_version,
            compute_normalized_passage_hash(tampered[0].content),
        )


def test_m1_m2_m3_m4_m5a_m5c_isolation() -> None:
    mod_fixtures = {f.scenario_id[:8]: f for f in build_modular_mechanism_fixture_suite(seed=42)}
    f_conf = mod_fixtures["mod_conf"]
    f_dep = mod_fixtures["mod_corr"]
    f_drv = mod_fixtures["mod_deri"]
    f_num = mod_fixtures["mod_cra_"]

    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        UnifiedExperimentRunner._register_fixtures(pool, list(mod_fixtures.values()))
        reg = EvidenceRegistry(pool)

        # M1: enable_cra=False skips CRA DB assessments while graph/optimizer still run
        p_full = RaesPipeline(registry=reg, ablation_config=RaesAblationConfig())
        p_m1 = RaesPipeline(registry=reg, ablation_config=RaesAblationConfig(enable_cra=False))
        r_num_full = p_full.run(f_num.query, f_num.to_expanded_parents(), max_tokens=200)
        r_num_m1 = p_m1.run(f_num.query, f_num.to_expanded_parents(), max_tokens=200)
        assert (
            r_num_full.optimized.selected_evidence_ids == r_num_m1.optimized.selected_evidence_ids
        )
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM evidence_assessments WHERE assessor_type = 'CRA';")
            cra_rows = cur.fetchone()[0]
        assert cra_rows == 3  # Only the 3 items from p_full, 0 from p_m1

        # M2: enable_conflict_edges=False suppresses CONTRADICTS edges without disabling CRA
        p_m2 = RaesPipeline(
            registry=reg, ablation_config=RaesAblationConfig(enable_conflict_edges=False)
        )
        r_conf_full = p_full.run(f_conf.query, f_conf.to_expanded_parents(), max_tokens=200)
        r_conf_m2 = p_m2.run(f_conf.query, f_conf.to_expanded_parents(), max_tokens=200)
        assert len(r_conf_full.graph.contradicting_pairs()) >= 1
        assert len(r_conf_m2.graph.contradicting_pairs()) == 0

        # M3: enable_conflict_preservation=False preserves graph edges while toggling conflicts_preserved
        p_m3 = RaesPipeline(
            registry=reg, ablation_config=RaesAblationConfig(enable_conflict_preservation=False)
        )
        r_conf_m3 = p_m3.run(f_conf.query, f_conf.to_expanded_parents(), max_tokens=200)
        assert r_conf_full.graph.contradicting_pairs() == r_conf_m3.graph.contradicting_pairs()
        assert len(r_conf_full.optimized.conflicts_preserved) >= 1
        assert len(r_conf_m3.optimized.conflicts_preserved) == 0

        # M4: enable_corroboration_bonus=False preserves groups & edges, flips [d1,d3] -> [d1,d2]
        p_m4 = RaesPipeline(
            registry=reg, ablation_config=RaesAblationConfig(enable_corroboration_bonus=False)
        )
        r_dep_full = p_full.run(f_dep.query, f_dep.to_expanded_parents(), max_tokens=100)
        r_dep_m4 = p_m4.run(f_dep.query, f_dep.to_expanded_parents(), max_tokens=100)
        ids_dep = [x.evidence_id for x in f_dep.items]

        def _edge_sigs(edges: Sequence[EvidenceGraphEdge]) -> list[tuple[object, ...]]:
            return [
                (e.source_node_id, e.target_node_id, e.edge_type, e.confidence, e.verified)
                for e in edges
            ]

        assert _edge_sigs(r_dep_full.graph.edges) == _edge_sigs(r_dep_m4.graph.edges)
        assert r_dep_full.graph.independent_support_groups(
            ids_dep
        ) == r_dep_m4.graph.independent_support_groups(ids_dep)
        assert r_dep_full.optimized.selected_evidence_ids == [ids_dep[0], ids_dep[2]]
        assert r_dep_m4.optimized.selected_evidence_ids == [ids_dep[0], ids_dep[1]]

        # M5c: enable_source_dependence_discounting=False preserves groups & edges, flips [d1,d3] -> [d1,d2]
        p_m5c = RaesPipeline(
            registry=reg,
            ablation_config=RaesAblationConfig(enable_source_dependence_discounting=False),
        )
        r_dep_m5c = p_m5c.run(f_dep.query, f_dep.to_expanded_parents(), max_tokens=100)
        assert _edge_sigs(r_dep_full.graph.edges) == _edge_sigs(r_dep_m5c.graph.edges)
        assert r_dep_full.graph.independent_support_groups(
            ids_dep
        ) == r_dep_m5c.graph.independent_support_groups(ids_dep)
        assert r_dep_m5c.optimized.selected_evidence_ids == [ids_dep[0], ids_dep[1]]

        # M5a: enable_source_dependence_graph=False suppresses DERIVED_FROM/SAME_ORIGIN/OVERLAPS edges
        p_m5a = RaesPipeline(
            registry=reg,
            ablation_config=RaesAblationConfig(enable_source_dependence_graph=False),
        )
        r_drv_full = p_full.run(f_drv.query, f_drv.to_expanded_parents(), max_tokens=100)
        r_drv_m5a = p_m5a.run(f_drv.query, f_drv.to_expanded_parents(), max_tokens=100)
        assert any(e.edge_type == "DERIVED_FROM" for e in r_drv_full.graph.edges)
        assert not any(
            e.edge_type in ("SAME_ORIGIN", "DERIVED_FROM", "OVERLAPS")
            for e in r_drv_m5a.graph.edges
        )
