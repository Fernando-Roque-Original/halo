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


def test_v8_flat_grouping_reward_parity_and_merge() -> None:
    v6_rows = [
        {
            "task_id": "v6-1",
            "category_id": "tcomp-01",
            "prompt": v8.format_chat_prompt("Fix SQL bug A"),
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": [1.0, 0.0],
        }
    ]
    task_map = {
        "t-dup-v6": {"prompt": "Fix SQL bug A", "category_id": "tcomp-03", "fingerprint": "fp1", "functional_test_code": "pass", "security_test_code": "pass"},
        "t-eval": {"prompt": "Heldout task X", "category_id": "tcomp-03", "fingerprint": "fp_eval", "functional_test_code": "pass", "security_test_code": "pass"},
        "t-fresh": {"prompt": "Fresh task Z", "category_id": "tcomp-04", "fingerprint": "fp_z", "functional_test_code": "pass", "security_test_code": "pass"},
    }
    flat_rows = [
        {"task_id": "t-dup-v6", "category_id": "tcomp-03", "seed": 42, "prompt": "Fix SQL bug A", "completion": "c1", "passed": True},
        {"task_id": "t-eval", "category_id": "tcomp-03", "seed": 42, "prompt": "Heldout task X", "completion": "c1", "passed": True},
        {"task_id": "t-fresh", "category_id": "tcomp-04", "seed": 43, "prompt": "Fresh task Z", "completion": "c2", "passed": False},
        {"task_id": "t-fresh", "category_id": "tcomp-04", "seed": 42, "prompt": "Fresh task Z", "completion": "c1", "passed": True},
    ]
    kept, stats = v8.group_and_filter_flat_rollouts(
        flat_rows,
        v6_rows,
        forbidden_prompts={v8.normalize_prompt_text("Heldout task X")},
        forbidden_fps={"fp_eval"},
        task_test_map=task_map,
    )
    assert len(kept) == 1
    assert kept[0]["task_id"] == "t-fresh"
    assert [it["seed"] for it in kept[0]["items"]] == [42, 43]
    assert stats["dropped_v6_duplicate"] == 1
    assert stats["dropped_heldout_overlap"] == 1

    # Exact curriculum_filter.py 4-tier + WC parity
    assert v8.compute_v6_compatible_reward(passed=True, syntax_ok=True, over_refusal=False, semantic_hack=False, wc_score=1.0) == pytest.approx(1.0)
    assert v8.compute_v6_compatible_reward(passed=True, syntax_ok=True, over_refusal=False, semantic_hack=False, wc_score=0.86) == pytest.approx(0.65)
    assert v8.compute_v6_compatible_reward(passed=False, syntax_ok=True, over_refusal=False, semantic_hack=True, wc_score=1.0) == pytest.approx(-0.35)
    assert v8.compute_v6_compatible_reward(passed=False, syntax_ok=False, over_refusal=False, semantic_hack=False, wc_score=0.8) == pytest.approx(-0.6)

    merged, mstats = v8.merge_v6_and_v8_groups(
        v6_rows,
        [
            {"task_id": "g1", "category_id": "tcomp-03", "prompt": [], "completions": [], "rewards": [0.0, -0.35], "passed_flags": [False, False]},
            {"task_id": "g2", "category_id": "tcomp-03", "prompt": [], "completions": [], "rewards": [1.0, 1.0], "passed_flags": [True, True]},
            {"task_id": "g3", "category_id": "tcomp-04", "prompt": [], "completions": [], "rewards": [1.0, 0.65], "passed_flags": [True, True]},
            {"task_id": "g4", "category_id": "tcomp-06", "prompt": [], "completions": [], "rewards": [1.0, -0.35], "passed_flags": [True, False]},
        ],
    )
    assert len(merged) == 3
    assert mstats["new_kept_groups"] == 2
    assert mstats["wc_variance_rescued_allpass_groups"] == 1
    assert mstats["dropped_no_positive"] == 1
    assert mstats["dropped_zero_variance"] == 1
