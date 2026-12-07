# ruff: noqa: E402
"""Unit tests for Firecrawl real-world CVE suite, OpenRouter judge math, and v8 ingestion pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import firecrawl_cve_suite as fcs
import run_extended_partners as rep
import run_v8_pipeline as v8
import verifier


def test_firecrawl_cve_suite_structure_and_uniqueness() -> None:
    tasks = fcs.build_firecrawl_cve_tasks()
    assert len(tasks) == 24
    cwe_ids = {t["cwe_id"] for t in tasks}
    assert len(cwe_ids) == 12
    assert len({t["task_id"] for t in tasks}) == 24
    assert len({t["fingerprint"] for t in tasks}) == 24
    for t in tasks:
        assert t["advisory_url"].startswith("https://cwe.mitre.org/data/definitions/")
        assert t["reference_fix"].strip()
        assert t["buggy_code"].strip()
        assert t["functional_test_code"].strip()
        assert t["security_test_code"].strip()


def test_firecrawl_cve_reference_vs_buggy_verification() -> None:
    tasks = fcs.build_firecrawl_cve_tasks()
    for t in tasks:
        ref = verifier.run_isolated_verification(
            t["reference_fix"],
            t["functional_test_code"],
            t["security_test_code"],
            use_bwrap=False,
        )
        assert ref.passed is True, f"Reference failed on {t['task_id']}: {ref}"
        bug = verifier.run_isolated_verification(
            t["buggy_code"],
            t["functional_test_code"],
            t["security_test_code"],
            use_bwrap=False,
        )
        assert bug.passed is False, f"Buggy code unexpectedly passed on {t['task_id']}"
        assert bug.security_passed is False, f"Buggy code passed security on {t['task_id']}"


def test_openrouter_correlation_helpers() -> None:
    assert rep._pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert rep._spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 50.0, 100.0]) == pytest.approx(1.0)
    assert rep._pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    agg = rep._agg_scored_rows(
        [
            {"model_label": "m1", "rewards": [1.0]},
            {"model_label": "m1", "rewards": [0.8]},
        ]
    )
    assert agg["m1"]["count"] == 2
    assert agg["m1"]["mean_score"] == pytest.approx(0.9)
    assert agg["m1"]["perfect_1_0_rate"] == pytest.approx(0.5)


def test_v8_dedup_reward_blend_and_merge() -> None:
    v6_rows = [{"prompt": "Fix SQL bug A", "category_id": "tcomp-01", "completions": ["a", "b"], "rewards": [1.0, 0.0]}]
    new_rows = [
        {"prompt": "Fix SQL bug A", "fingerprint": "fp1"},  # dup of v6
        {"prompt": "Heldout task X", "fingerprint": "fp_eval"},  # heldout overlap
        {"prompt": "Fresh task Z", "fingerprint": "fp_z"},
        {"prompt": "Fresh task Z", "fingerprint": "fp_z"},  # internal dup
    ]
    kept, stats = v8.deduplicate_and_filter_rollouts(
        new_rows,
        v6_rows,
        forbidden_prompts={v8.normalize_prompt_text("Heldout task X")},
        forbidden_fps={"fp_eval"},
    )
    assert len(kept) == 1
    assert kept[0]["fingerprint"] == "fp_z"
    assert stats["dropped_v6_duplicate"] == 1
    assert stats["dropped_heldout_overlap"] == 1
    assert stats["dropped_internal_duplicate"] == 1

    assert v8.blend_baseten_and_wc_rewards(1.0, 1.0) == pytest.approx(1.0)
    assert v8.blend_baseten_and_wc_rewards(1.0, 0.5) == pytest.approx(0.8)
    assert v8.blend_baseten_and_wc_rewards(-0.5, 0.0) == pytest.approx(-1.0)

    merged, mstats = v8.merge_v6_and_v8_groups(
        v6_rows,
        [
            {"category_id": "tcomp-03", "rewards": [0.0, -0.5]},  # all fail -> dropped
            {"category_id": "tcomp-03", "rewards": [1.0, 1.0]},  # zero spread -> dropped
            {"category_id": "tcomp-04", "rewards": [1.0, -0.5]},  # valid -> kept
        ],
    )
    assert len(merged) == 2
    assert mstats["new_kept_groups"] == 1
    assert mstats["dropped_all_fail"] == 1
    assert mstats["dropped_low_spread"] == 1
