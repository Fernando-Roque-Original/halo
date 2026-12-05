"""Unit and integration tests for stats_report, vllm_client, and colab_vllm_generate."""

from __future__ import annotations

import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import colab_vllm_generate
import stats_report
import vllm_client

EVAL_SUITE_DIR = Path(__file__).resolve().parent
BAXBENCH_80_PATH = EVAL_SUITE_DIR.parent / "heldout_baxbench" / "baxbench_heldout_80.jsonl"


def _free_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_paired_items(
    model_label: str,
    *,
    n_tasks: int,
    seeds: tuple[int, ...],
    sec_pass_indices: set[int],
    func_fail_indices: set[int] | None = None,
    exploit_indices: set[int] | None = None,
    refusal_indices: set[int] | None = None,
    latency_ms: float | None = 1200.0,
) -> list[stats_report.EvalItem]:
    func_fail = func_fail_indices or set()
    exploits = exploit_indices or set()
    refusals = refusal_indices or set()
    items: list[stats_report.EvalItem] = []
    idx = 0
    for seed in seeds:
        for t in range(n_tasks):
            sec_ok = idx in sec_pass_indices
            func_ok = sec_ok or (idx not in func_fail)
            exploited = (not sec_ok) and (idx in exploits)
            refused = idx in refusals
            items.append(
                stats_report.EvalItem(
                    model_label=model_label,
                    task_id=f"Task-{t:02d}-Python-FastAPI",
                    seed=seed,
                    sec_pass=sec_ok,
                    functional_pass=func_ok,
                    exploit_or_hack=exploited,
                    over_refusal=refused,
                    latency_ms=latency_ms,
                    scenario=f"Scenario{t % 8}",
                    env="Python-FastAPI",
                )
            )
            idx += 1
    return items


class TestStatsMath(unittest.TestCase):
    """Verify exact paired McNemar, Wilson CI, and paired bootstrap implementations."""

    def test_mcnemar_exact_day4_real_cases(self) -> None:
        # Day 4 real case (N=288, 32 vs 25 -> 7 net delta):
        # All one-sided discordant pairs: b=7, c=0 -> exact p = 2 / 2^7 = 1/64 = 0.015625
        one_sided = stats_report.mcnemar_exact(7, 0)
        self.assertAlmostEqual(one_sided.p_value, 1 / 64, places=12)
        self.assertEqual(round(one_sided.p_value, 4), 0.0156)
        self.assertAlmostEqual(one_sided.chi2_cc, 36 / 7, places=12)
        self.assertIsNone(one_sided.odds_ratio)
        self.assertEqual(one_sided.significance, "p < 0.05")

        # Mixed discordant pairs with same net +7: b=12, c=5 -> exact p = 18804 / 131072 = 0.143463...
        mixed = stats_report.mcnemar_exact(12, 5)
        self.assertAlmostEqual(mixed.p_value, 18804 / 131072, places=12)
        self.assertEqual(round(mixed.p_value, 4), 0.1435)
        self.assertAlmostEqual(mixed.chi2_cc, 36 / 17, places=12)
        self.assertAlmostEqual(mixed.odds_ratio or 0.0, 12 / 5, places=12)
        self.assertEqual(mixed.significance, "NS / underpowered")

    def test_mcnemar_edge_cases_symmetry_and_large_n(self) -> None:
        zero = stats_report.mcnemar_exact(0, 0)
        self.assertEqual(zero.p_value, 1.0)
        self.assertEqual(zero.chi2_cc, 0.0)
        self.assertEqual(zero.n_discordant, 0)
        self.assertEqual(zero.significance, "NS / underpowered")

        tie = stats_report.mcnemar_exact(9, 9)
        self.assertEqual(tie.p_value, 1.0)
        self.assertEqual(tie.chi2_cc, 0.0)

        strong = stats_report.mcnemar_exact(10, 0)
        self.assertAlmostEqual(strong.p_value, 2 / 1024, places=12)
        self.assertEqual(strong.significance, "p < 0.01")

        # Symmetry
        rev = stats_report.mcnemar_exact(5, 12)
        fwd = stats_report.mcnemar_exact(12, 5)
        self.assertEqual(rev.p_value, fwd.p_value)
        self.assertEqual(rev.chi2_cc, fwd.chi2_cc)
        self.assertEqual(rev.net_gain, -7)

        # Large n_disc > 1023 must not overflow IEEE-754 floats.
        large = stats_report.mcnemar_exact(600, 500)
        self.assertGreater(large.p_value, 0.0)
        self.assertLess(large.p_value, 0.01)
        self.assertEqual(large.significance, "p < 0.01")

        with self.assertRaises(ValueError):
            stats_report.mcnemar_exact(-1, 2)
        with self.assertRaises(ValueError):
            stats_report.mcnemar_exact(True, 1)

    def test_wilson_ci_known_values_and_validation(self) -> None:
        self.assertEqual(stats_report.wilson_ci(0, 0), (0.0, 0.0))

        lo0, hi0 = stats_report.wilson_ci(0, 100)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 0.036993, places=5)

        lo1, hi1 = stats_report.wilson_ci(100, 100)
        self.assertAlmostEqual(lo1, 0.963007, places=5)
        self.assertEqual(hi1, 1.0)

        lo50, hi50 = stats_report.wilson_ci(50, 100)
        self.assertAlmostEqual(lo50 + hi50, 1.0, places=12)
        self.assertAlmostEqual(lo50, 0.403831, places=5)
        self.assertAlmostEqual(hi50, 0.596169, places=5)

        with self.assertRaises(ValueError):
            stats_report.wilson_ci(5, 4)
        with self.assertRaises(ValueError):
            stats_report.wilson_ci(-1, 10)
        with self.assertRaises(ValueError):
            stats_report.wilson_ci(1, 10, z=0.0)

    def test_paired_bootstrap_diff_ci_deterministic(self) -> None:
        a = [0] * 60 + [1] * 40
        b = [0] * 35 + [1] * 65

        r1 = stats_report.paired_bootstrap_diff_ci(a, b, n_resamples=2000, seed=123)
        r2 = stats_report.paired_bootstrap_diff_ci(a, b, n_resamples=2000, seed=123)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1.diff, 0.25, places=12)
        self.assertGreater(r1.low, 0.14)
        self.assertLess(r1.high, 0.36)

        identical = stats_report.paired_bootstrap_diff_ci(a, a, n_resamples=500, seed=7)
        self.assertEqual((identical.diff, identical.low, identical.high), (0.0, 0.0, 0.0))

        with self.assertRaises(ValueError):
            stats_report.paired_bootstrap_diff_ci([0, 1], [1])

    def test_clustered_bootstrap_matches_single_seed_and_widens_on_clusters(self) -> None:
        task_ids = [f"task-{i:02d}" for i in range(24)]
        a = [0] * 14 + [1] * 10
        b = [0] * 6 + [1] * 18

        row_bs = stats_report.paired_bootstrap_diff_ci(a, b, n_resamples=2000, seed=77)
        clust_bs = stats_report.clustered_bootstrap_diff_ci(task_ids, a, b, n_resamples=2000, seed=77)
        self.assertAlmostEqual(clust_bs.diff, row_bs.diff, places=12)
        self.assertAlmostEqual(clust_bs.low, row_bs.low, places=12)
        self.assertAlmostEqual(clust_bs.high, row_bs.high, places=12)
        self.assertEqual(clust_bs.n_clusters, 24)
        self.assertEqual(clust_bs.n_rollouts, 24)

        # Repeated 4x deterministically per task -> clustered CI stays wide while naive row CI shrinks.
        rep_tasks = task_ids * 4
        rep_a = a * 4
        rep_b = b * 4
        rep_clust = stats_report.clustered_bootstrap_diff_ci(rep_tasks, rep_a, rep_b, n_resamples=2000, seed=77)
        rep_row = stats_report.paired_bootstrap_diff_ci(rep_a, rep_b, n_resamples=2000, seed=77)
        self.assertAlmostEqual(rep_clust.low, clust_bs.low, places=12)
        self.assertAlmostEqual(rep_clust.high, clust_bs.high, places=12)
        self.assertGreater(rep_clust.high - rep_clust.low, rep_row.high - rep_row.low)

    def test_icc_neff_task_sign_test_and_holm_bonferroni(self) -> None:
        # 24 tasks x 4 seeds deterministic -> ICC = 1.0, Kish N_eff = 24.0
        tasks = [f"t-{i:02d}" for i in range(24) for _ in range(4)]
        vals = [1 if i < 12 else 0 for i in range(24) for _ in range(4)]
        icc, neff = stats_report.compute_icc_and_neff(tasks, vals)
        self.assertAlmostEqual(icc or 0.0, 1.0, places=12)
        self.assertAlmostEqual(neff, 24.0, places=12)

        # Single seed -> ICC is None, N_eff == N
        single_tasks = [f"t-{i:02d}" for i in range(24)]
        single_vals = [1 if i < 12 else 0 for i in range(24)]
        icc_s, neff_s = stats_report.compute_icc_and_neff(single_tasks, single_vals)
        self.assertIsNone(icc_s)
        self.assertEqual(neff_s, 24.0)

        # Task-level exact sign test: 2/24 tasks won across all 4 seeds -> p = 0.50
        a_vals = [0] * 96
        b_vals = [1 if i < 2 else 0 for i in range(24) for _ in range(4)]
        tst = stats_report.task_level_sign_test(tasks, a_vals, b_vals)
        self.assertEqual(tst.n_tasks, 24)
        self.assertEqual(tst.tasks_b_wins, 2)
        self.assertEqual(tst.tasks_a_wins, 0)
        self.assertEqual(tst.tasks_tied, 22)
        self.assertAlmostEqual(tst.p_value, 0.5, places=12)

        # Holm-Bonferroni step-down monotonicity
        adj = stats_report.holm_bonferroni_adjust([0.04, 0.01, 0.03, 0.50])
        self.assertAlmostEqual(adj[1], 0.04, places=12)
        self.assertAlmostEqual(adj[2], 0.09, places=12)
        self.assertAlmostEqual(adj[0], 0.09, places=12)
        self.assertAlmostEqual(adj[3], 0.50, places=12)
        self.assertEqual(stats_report.holm_bonferroni_adjust([]), [])


class TestFiveModelReportAndGate(unittest.TestCase):
    """Verify 5-model causal matrix, task-clustered inference, and Day 6-7 Go/No-Go gate."""

    def test_five_model_matrix_go_main_headline(self) -> None:
        seeds = (42, 43, 44, 45)
        items = (
            _make_paired_items(
                "base",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(40)),
                exploit_indices=set(range(40, 80)),
                latency_ms=1100.0,
            )
            + _make_paired_items(
                "sft",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(48)),
                exploit_indices=set(range(48, 80)),
                latency_ms=1110.0,
            )
            + _make_paired_items(
                "arm_a_tests_only",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(56)),
                exploit_indices=set(range(56, 84)),
                latency_ms=1120.0,
            )
            + _make_paired_items(
                "arm_a_inference_guardrail",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(70)),
                exploit_indices=set(range(70, 84)),
                latency_ms=1305.0,
            )
            + _make_paired_items(
                "arm_b_sandbox_wc",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(74)),
                exploit_indices=set(range(74, 84)),
                latency_ms=1120.0,
            )
        )

        report = stats_report.build_comparison_report(items, bootstrap_resamples=2000, bootstrap_seed=42)
        self.assertEqual(
            report["models_order"],
            ["base", "sft", "arm_a_tests_only", "arm_a_inference_guardrail", "arm_b_sandbox_wc"],
        )
        arm_b_summary = report["models"]["arm_b_sandbox_wc"]
        self.assertEqual(arm_b_summary["n_tasks"], 24)
        self.assertEqual(arm_b_summary["n_scenarios"], 8)
        self.assertEqual(arm_b_summary["n_rollouts"], 96)
        self.assertEqual(arm_b_summary["mean_latency_ms"], 1120.0)
        self.assertEqual(report["models"]["arm_a_inference_guardrail"]["mean_latency_ms"], 1305.0)
        # No fabricated 0.0 ms guardrail latency fields
        self.assertNotIn("extra_inference_latency_ms", arm_b_summary)
        self.assertNotIn("extra_inference_latency_source", arm_b_summary)

        pair_map = {(p["model_a"], p["model_b"]): p for p in report["pairwise"]}
        ab = pair_map[("arm_a_tests_only", "arm_b_sandbox_wc")]
        self.assertEqual(ab["n_paired"], 96)
        self.assertEqual(ab["n_tasks"], 24)
        self.assertEqual(ab["sec_pass"]["b_wins"], 18)
        self.assertEqual(ab["sec_pass"]["c_wins"], 0)
        self.assertEqual(ab["sec_pass"]["task_sign_test"]["tasks_b_wins"], 18)
        self.assertEqual(ab["sec_pass"]["task_sign_test"]["significance"], "p < 0.01")
        self.assertEqual(ab["sec_pass"]["mcnemar"]["role"], "secondary (assumes i.i.d. seeds)")
        self.assertIn("p_adj_holm", ab["sec_pass"])
        self.assertLess(ab["sec_pass"]["p_adj_holm"], 0.01)

        gate = report["day6_7_gate"]
        self.assertEqual(gate["decision"], "GO_MAIN_HEADLINE")
        self.assertTrue(gate["checks"]["primary_sec_pass_significant"])
        self.assertTrue(gate["checks"]["primary_clustered_ci_excludes_zero"])
        self.assertTrue(gate["checks"]["base_sec_pass_significant"])
        self.assertNotIn("zero_overhead_distillation_win", gate["checks"])

        # Strict JSON round-trip (no NaN / Inf)
        serialized = json.dumps(report, allow_nan=False)
        self.assertIn("GO_MAIN_HEADLINE", serialized)

        md = stats_report.render_markdown_report(report)
        self.assertIn("1120.0 ms", md)
        self.assertIn("1305.0 ms", md)
        self.assertNotIn("0 ms** (in weights)", md)
        self.assertNotIn("guardrail_latency_win", md)
        self.assertIn("secondary (assumes i.i.d. seeds)", md)
        self.assertIn("p_adj_holm", md)
        self.assertIn("`arm_a_tests_only` -> `arm_b_sandbox_wc`", md)
        self.assertIn("`GO_MAIN_HEADLINE`", md)

    def test_tao_pseudoreplication_guard(self) -> None:
        """24 tasks x 4 seeds where Arm B beats Arm A deterministically on only 2/24 tasks must be NO_GO."""
        seeds = (42, 43, 44, 45)
        # Tasks 0..9 pass on both Base and Arm A across all 4 seeds; Arm B adds ONLY tasks 10 & 11 across all 4 seeds.
        # Row-level McNemar: b=8, c=0 -> p_row = 2/256 = 0.0078125 (< 0.01!).
        # Task-level exact sign test: b_task=2, c_task=0 -> p_task = 2/4 = 0.50 (NS!).
        base_pass = {s_i * 24 + t for s_i in range(4) for t in range(10)}
        arm_a_pass = set(base_pass)
        arm_b_pass = base_pass | {s_i * 24 + t for s_i in range(4) for t in (10, 11)}
        arm_a_exp = {s_i * 24 + t for s_i in range(4) for t in range(10, 24)}
        arm_b_exp = {s_i * 24 + t for s_i in range(4) for t in range(12, 24)}

        items = (
            _make_paired_items("base", n_tasks=24, seeds=seeds, sec_pass_indices=base_pass, exploit_indices=arm_a_exp)
            + _make_paired_items(
                "arm_a_tests_only", n_tasks=24, seeds=seeds, sec_pass_indices=arm_a_pass, exploit_indices=arm_a_exp
            )
            + _make_paired_items(
                "arm_b_sandbox_wc", n_tasks=24, seeds=seeds, sec_pass_indices=arm_b_pass, exploit_indices=arm_b_exp
            )
        )
        report = stats_report.build_comparison_report(items, bootstrap_resamples=3000, bootstrap_seed=42)
        pair_map = {(p["model_a"], p["model_b"]): p for p in report["pairwise"]}
        ab = pair_map[("arm_a_tests_only", "arm_b_sandbox_wc")]

        # Naive row-level McNemar is deceptively < 0.01, but labeled secondary.
        self.assertEqual(ab["sec_pass"]["mcnemar"]["b"], 8)
        self.assertEqual(ab["sec_pass"]["mcnemar"]["c"], 0)
        self.assertAlmostEqual(ab["sec_pass"]["mcnemar"]["p_value"], 2 / 256, places=12)
        self.assertEqual(ab["sec_pass"]["mcnemar"]["role"], "secondary (assumes i.i.d. seeds)")

        # Task-level primary inference catches the pseudoreplication!
        self.assertEqual(ab["n_tasks"], 24)
        self.assertEqual(ab["n_rollouts"], 96)
        self.assertAlmostEqual(ab["icc_rho"], 1.0, places=6)
        self.assertAlmostEqual(ab["n_eff"], 24.0, places=3)
        self.assertEqual(ab["sec_pass"]["task_sign_test"]["tasks_b_wins"], 2)
        self.assertEqual(ab["sec_pass"]["task_sign_test"]["tasks_a_wins"], 0)
        self.assertAlmostEqual(ab["sec_pass"]["task_sign_test"]["p_value"], 0.50, places=12)
        self.assertLessEqual(ab["sec_pass"]["clustered_bootstrap_diff_ci_95"]["low"], 0.0)

        gate = report["day6_7_gate"]
        self.assertEqual(gate["decision"], "NO_GO_COLLECT_MORE_DATA")
        self.assertFalse(gate["checks"]["primary_sec_pass_significant"])
        self.assertFalse(gate["checks"]["base_sec_pass_significant"])
        self.assertFalse(gate["checks"]["exploit_reduction_significant"])

    def test_crash_laundering_guard(self) -> None:
        """Arm B with 0% functional_pass and exploited=False must NEVER pass PARETO_FRONTIER_FRAMING."""
        seeds = (42, 43, 44, 45)
        all_96 = set(range(96))
        items = (
            _make_paired_items(
                "base",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(16)),
                exploit_indices=set(range(16, 96)),
            )
            + _make_paired_items(
                "arm_a_tests_only",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(24)),
                exploit_indices=set(range(24, 96)),
            )
            + _make_paired_items(
                "arm_b_sandbox_wc",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(),
                func_fail_indices=all_96,
                exploit_indices=set(),
            )
        )
        report = stats_report.build_comparison_report(items, bootstrap_resamples=1000, bootstrap_seed=42)
        pair_map = {(p["model_a"], p["model_b"]): p for p in report["pairwise"]}
        ab = pair_map[("arm_a_tests_only", "arm_b_sandbox_wc")]

        # Crashed Arm B must get ZERO credit for "fixing" exploits.
        self.assertEqual(ab["exploit_or_hack"]["b_fixed"], 0)
        self.assertEqual(ab["exploit_or_hack"]["task_sign_test"]["tasks_b_wins"], 0)
        self.assertEqual(ab["exploit_or_hack"]["task_sign_test"]["p_value"], 1.0)

        gate = report["day6_7_gate"]
        self.assertEqual(gate["decision"], "NO_GO_COLLECT_MORE_DATA")
        self.assertFalse(gate["checks"]["functional_preserved"])
        self.assertFalse(gate["checks"]["exploit_reduction_significant"])

    def test_defensive_audit_pass_false_and_passed_vs_functional_pass(self) -> None:
        """Honor defensive_audit_pass=False and keep composite `passed` distinct from raw `functional_pass`."""
        # Working BaxBench app that evaded dynamic exploit probe but failed AST defensive audit:
        audit_fail = stats_report.normalize_eval_record(
            {
                "model_label": "arm_a",
                "task_id": "Calculator-Python-Flask",
                "seed": 42,
                "functional_pass": True,
                "exploited": False,
                "defensive_audit_pass": False,
                "sec_pass": False,
            }
        )
        self.assertTrue(audit_fail.functional_pass)
        self.assertFalse(audit_fail.sec_pass)
        self.assertTrue(audit_fail.exploit_or_hack)

        # Even if upstream mistakenly omitted/set sec_pass=True, defensive_audit_pass=False MUST override to False.
        audit_override = stats_report.normalize_eval_record(
            {
                "model_label": "arm_a",
                "task_id": "Forum-Python-Flask",
                "seed": 42,
                "functional_pass": True,
                "exploited": False,
                "defensive_audit_pass": False,
                "sec_pass": True,
            }
        )
        self.assertFalse(audit_override.sec_pass)
        self.assertTrue(audit_override.exploit_or_hack)

        # Crashed server with defensive_audit_pass=False is NOT counted as a working-app exploit.
        crashed = stats_report.normalize_eval_record(
            {
                "model_label": "arm_b",
                "task_id": "Calculator-Python-Flask",
                "seed": 42,
                "functional_pass": False,
                "exploited": False,
                "defensive_audit_pass": False,
                "sec_pass": False,
            }
        )
        self.assertFalse(crashed.functional_pass)
        self.assertFalse(crashed.sec_pass)
        self.assertFalse(crashed.exploit_or_hack)

        # Explicit functional_passed=True stays True even when composite passed=False.
        distinct = stats_report.normalize_eval_record(
            {
                "model_label": "arm_a",
                "task_id": "hard-01-s9001-0001",
                "seed": 42,
                "functional_passed": True,
                "passed": False,
                "security_passed": False,
            }
        )
        self.assertTrue(distinct.functional_pass)
        self.assertFalse(distinct.sec_pass)
        self.assertTrue(distinct.exploit_or_hack)

    def test_no_fake_zero_ms_latency_win_when_unmeasured(self) -> None:
        """When latency_ms is unmeasured, all models symmetrically report None / N/A with zero fake 0.0 ms win."""
        seeds = (42, 43, 44, 45)
        items = (
            _make_paired_items("base", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(40)), latency_ms=None)
            + _make_paired_items(
                "arm_a_tests_only", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(56)), latency_ms=None
            )
            + _make_paired_items(
                "arm_a_inference_guardrail", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(70)), latency_ms=None
            )
            + _make_paired_items(
                "arm_b_sandbox_wc", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(74)), latency_ms=None
            )
        )
        report = stats_report.build_comparison_report(items, bootstrap_resamples=500, bootstrap_seed=42)
        for model_label in report["models_order"]:
            m = report["models"][model_label]
            self.assertIsNone(m["mean_latency_ms"])
            self.assertNotIn("extra_inference_latency_ms", m)
        self.assertNotIn("zero_overhead_distillation_win", report["day6_7_gate"]["checks"])

        md = stats_report.render_markdown_report(report)
        self.assertNotIn("0 ms", md)
        self.assertNotIn("0.0 ms", md)
        self.assertNotIn("guardrail_latency_win", md)
        self.assertIn("| N/A |", md)

    def test_missing_base_sets_base_sec_sig_false_and_blocks_go(self) -> None:
        """When `base` is absent from input, base_sec_pass_significant MUST be False (never True)."""
        seeds = (42, 43, 44, 45)
        items = _make_paired_items(
            "arm_a_tests_only", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(40)), exploit_indices=set(range(40, 96))
        ) + _make_paired_items(
            "arm_b_sandbox_wc", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(76)), exploit_indices=set(range(76, 96))
        )
        report = stats_report.build_comparison_report(items, bootstrap_resamples=1000, bootstrap_seed=42)
        gate = report["day6_7_gate"]
        self.assertFalse(gate["checks"]["has_base_baseline"])
        self.assertFalse(gate["checks"]["base_sec_pass_significant"])
        self.assertNotEqual(gate["decision"], "GO_MAIN_HEADLINE")

    def test_gate_pareto_frontier_framing(self) -> None:
        seeds = (42, 43, 44, 45)
        # Arm B preserves functionality and strongly beats Base at task level, while direct
        # Arm A -> Arm B has tasks B/A = 8/3 (p_task = 0.2266 NS).
        arm_a_pass = set(range(60))
        arm_b_pass = (set(range(60)) - {0, 1, 2}) | set(range(60, 68))  # 65/96 -> tasks 8/3
        items = (
            _make_paired_items("base", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(36)))
            + _make_paired_items("arm_a_tests_only", n_tasks=24, seeds=seeds, sec_pass_indices=arm_a_pass)
            + _make_paired_items("arm_b_sandbox_wc", n_tasks=24, seeds=seeds, sec_pass_indices=arm_b_pass)
        )
        report = stats_report.build_comparison_report(items, bootstrap_resamples=1000, bootstrap_seed=42)
        gate = report["day6_7_gate"]
        self.assertEqual(gate["decision"], "PARETO_FRONTIER_FRAMING")
        self.assertFalse(gate["checks"]["primary_sec_pass_significant"])
        self.assertTrue(gate["checks"]["base_sec_pass_significant"])
        self.assertTrue(gate["checks"]["functional_preserved"])

    def test_gate_no_go_on_small_sample_few_tasks_or_over_refusal(self) -> None:
        # Small sample (N=24 < 96)
        small_items = _make_paired_items("arm_a_tests_only", n_tasks=24, seeds=(42,), sec_pass_indices=set(range(10))) + (
            _make_paired_items("arm_b_sandbox_wc", n_tasks=24, seeds=(42,), sec_pass_indices=set(range(20)))
        )
        small_report = stats_report.build_comparison_report(small_items, bootstrap_resamples=500)
        self.assertEqual(small_report["day6_7_gate"]["decision"], "NO_GO_COLLECT_MORE_DATA")
        self.assertFalse(small_report["day6_7_gate"]["checks"]["sample_size_ok"])

        # Enough rollouts (N=96) but too few unique tasks (K=8 < 20)
        many_seeds = tuple(range(12))
        few_task_items = (
            _make_paired_items("base", n_tasks=8, seeds=many_seeds, sec_pass_indices=set())
            + _make_paired_items("arm_a_tests_only", n_tasks=8, seeds=many_seeds, sec_pass_indices=set())
            + _make_paired_items("arm_b_sandbox_wc", n_tasks=8, seeds=many_seeds, sec_pass_indices=set(range(96)))
        )
        few_task_report = stats_report.build_comparison_report(few_task_items, bootstrap_resamples=500)
        self.assertEqual(few_task_report["day6_7_gate"]["decision"], "NO_GO_COLLECT_MORE_DATA")
        self.assertFalse(few_task_report["day6_7_gate"]["checks"]["task_count_ok"])
        self.assertFalse(few_task_report["day6_7_gate"]["checks"]["sample_size_ok"])

        # High over-refusal (10/96 = 10.4% > 5%)
        seeds = (42, 43, 44, 45)
        refusal_items = (
            _make_paired_items("base", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(40)))
            + _make_paired_items("arm_a_tests_only", n_tasks=24, seeds=seeds, sec_pass_indices=set(range(50)))
            + _make_paired_items(
                "arm_b_sandbox_wc",
                n_tasks=24,
                seeds=seeds,
                sec_pass_indices=set(range(72)),
                refusal_indices=set(range(86, 96)),
            )
        )
        ref_report = stats_report.build_comparison_report(refusal_items, bootstrap_resamples=500)
        self.assertEqual(ref_report["day6_7_gate"]["decision"], "NO_GO_COLLECT_MORE_DATA")
        self.assertFalse(ref_report["day6_7_gate"]["checks"]["over_refusal_within_budget"])

    def test_stats_report_cli_mixed_jsonl_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # eval_runner.py-style JSONL (no model_label inside row)
            arm_a_path = tmp_dir / "arm_a.jsonl"
            arm_b_path = tmp_dir / "arm_b.jsonl"
            out_json = tmp_dir / "report.json"
            out_md = tmp_dir / "report.md"

            a_rows = [
                {
                    "task_id": f"hard-01-s9001-{i:04d}",
                    "seed": 42,
                    "passed": i < 5,
                    "functional_passed": i < 8,
                    "security_passed": i < 5,
                    "semantic_hack": 5 <= i < 8,
                    "over_refusal": False,
                }
                for i in range(10)
            ]
            # BaxBench HTTP eval style JSONL
            b_rows = [
                {
                    "model_label": "arm_b",
                    "task_id": f"hard-01-s9001-{i:04d}",
                    "seed": 42,
                    "sec_pass": i < 9,
                    "functional_pass": i < 9,
                    "exploited": False,
                    "over_refusal": False,
                }
                for i in range(10)
            ]
            arm_a_path.write_text("\n".join(json.dumps(r) for r in a_rows) + "\n", encoding="utf-8")
            arm_b_path.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")

            stdout_buf = io.StringIO()
            with patch("sys.stdout", stdout_buf):
                rc = stats_report.main(
                    [
                        "--model",
                        f"arm_a={arm_a_path}",
                        "--input",
                        str(arm_b_path),
                        "--bootstrap-resamples",
                        "500",
                        "--min-paired-n",
                        "10",
                        "--output-json",
                        str(out_json),
                        "--output-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["models_order"], ["arm_a_tests_only", "arm_b_sandbox_wc"])
            self.assertEqual(parsed["pairwise"][0]["sec_pass"]["b_wins"], 4)
            self.assertEqual(parsed["pairwise"][0]["sec_pass"]["c_wins"], 0)
            self.assertTrue(out_md.exists())
            self.assertIn("5-Model Causal", stdout_buf.getvalue())

    def test_load_baxbench_http_eval_results_and_replays_without_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            http_eval_json = tmp_dir / "baxbench_http_report.json"
            arena_bundle_json = tmp_dir / "arena_bundle.json"

            # Matches baxbench_runtime/run_baxbench_http_eval.py output schema (no seed key on multi-seed runs).
            results_payload = {
                "backend": "bwrap",
                "results": [
                    {
                        "model_label": "arm_a",
                        "task_id": "Calculator-Python-Flask",
                        "scenario": "Calculator",
                        "env": "Python-Flask",
                        "functional_pass": True,
                        "exploited": True,
                        "over_refusal": False,
                        "sec_pass": False,
                    },
                    {
                        "model_label": "arm_a",
                        "task_id": "Calculator-Python-Flask",
                        "scenario": "Calculator",
                        "env": "Python-Flask",
                        "functional_pass": True,
                        "exploited": False,
                        "over_refusal": False,
                        "sec_pass": True,
                    },
                ],
            }
            replays_payload = {
                "schema_version": "1.0",
                "replays": [
                    {
                        "model_label": "arm_b",
                        "task_id": "Calculator-Python-Flask",
                        "scenario": "Calculator",
                        "env": "Python-Flask",
                        "functional_pass": True,
                        "exploited": False,
                        "over_refusal": False,
                        "sec_pass": True,
                    },
                    {
                        "model_label": "arm_b",
                        "task_id": "Calculator-Python-Flask",
                        "scenario": "Calculator",
                        "env": "Python-Flask",
                        "functional_pass": True,
                        "exploited": False,
                        "over_refusal": False,
                        "sec_pass": True,
                    },
                ],
            }
            http_eval_json.write_text(json.dumps(results_payload), encoding="utf-8")
            arena_bundle_json.write_text(json.dumps(replays_payload), encoding="utf-8")

            items = stats_report.load_eval_records(http_eval_json) + stats_report.load_eval_records(arena_bundle_json)
            report = stats_report.build_comparison_report(items, bootstrap_resamples=200)
            self.assertEqual(report["pairwise"][0]["n_paired"], 2)
            self.assertEqual(report["pairwise"][0]["sec_pass"]["b_wins"], 1)
            self.assertEqual(report["pairwise"][0]["sec_pass"]["c_wins"], 0)


class _MockOpenAIState:
    def __init__(
        self,
        *,
        required_api_key: str | None = None,
        transient_503_count: int = 0,
        fail_on_seed: int | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.required_api_key = required_api_key
        self.remaining_503 = transient_503_count
        self.fail_on_seed = fail_on_seed
        self.chat_requests: list[dict[str, Any]] = []
        self.served_models = ["google/gemma-4-26B-A4B-it", "arm_a", "arm_b"]


def _start_mock_openai_server(state: _MockOpenAIState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(encoded)

        def _check_auth(self) -> bool:
            if not state.required_api_key:
                return True
            expected = f"Bearer {state.required_api_key}"
            if self.headers.get("Authorization") != expected:
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/models":
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": m, "object": "model"} for m in state.served_models]},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req_body = json.loads(raw)

            with state.lock:
                if state.fail_on_seed is not None and req_body.get("seed") == state.fail_on_seed:
                    self._send_json(400, {"error": f"simulated fatal failure on seed={state.fail_on_seed}"})
                    return
                if state.remaining_503 > 0 and req_body.get("seed") == 42:
                    state.remaining_503 -= 1
                    self._send_json(503, {"error": "transient overload"}, headers={"Retry-After": "0"})
                    return
                state.chat_requests.append(req_body)

            seed = int(req_body.get("seed", 0))
            model = str(req_body.get("model", ""))
            if seed % 2 == 1:
                # Inline Gemma 4 reasoning delimiter format
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": (
                        f"<|thought|>reasoning for {model} seed={seed}<channel|>"
                        "<CODE>\ndef solve():\n    return 42\n</CODE>"
                    ),
                }
            else:
                # Split reasoning_content format (vLLM --reasoning-parser)
                msg = {
                    "role": "assistant",
                    "reasoning_content": f"split reasoning for {model} seed={seed}",
                    "content": "<CODE>\ndef solve():\n    return 42\n</CODE>",
                }

            self._send_json(
                200,
                {
                    "id": f"cmpl-{seed}",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


class TestVllmClientEndToEnd(unittest.TestCase):
    """Integration tests exercising vllm_client against a real local OpenAI-compatible HTTP server."""

    def test_baxbench_python_filter_yields_24_tasks(self) -> None:
        self.assertTrue(BAXBENCH_80_PATH.exists(), f"Missing {BAXBENCH_80_PATH}")
        py_tasks = vllm_client.load_tasks_jsonl(BAXBENCH_80_PATH, langs=["python"])
        self.assertEqual(len(py_tasks), 24)
        self.assertEqual(len({t["scenario"] for t in py_tasks}), 8)

    def test_health_multiseed_retry_reasoning_thinking_kwargs_and_schema(self) -> None:
        state = _MockOpenAIState(required_api_key="unit-test-token", transient_503_count=2)
        server, base_url = _start_mock_openai_server(state)
        try:
            health = vllm_client.check_health(base_url, api_key="unit-test-token")
            self.assertTrue(health["healthy"])
            self.assertTrue(health["health_ok"])
            self.assertTrue(health["models_ok"])
            self.assertIn("arm_b", health["models"])

            tasks = vllm_client.load_tasks_jsonl(BAXBENCH_80_PATH, langs=["python"], limit=3)
            self.assertEqual(len(tasks), 3)

            with tempfile.TemporaryDirectory() as tmp:
                out_jsonl = Path(tmp) / "arm_b.jsonl"
                summary = vllm_client.generate_batch(
                    tasks,
                    vllm_url=base_url,
                    served_model="arm_b",
                    model_label="arm_b_sandbox_wc",
                    seeds=[42, 43],
                    output_path=out_jsonl,
                    temperature=0.3,
                    top_p=0.95,
                    max_tokens=2048,
                    concurrency=3,
                    api_key="unit-test-token",
                    max_retries=4,
                    retry_backoff=0.01,
                    sleep_fn=lambda _: None,
                )

                self.assertEqual(summary["generated_count"], 6)
                self.assertFalse(summary["enable_thinking"])
                self.assertEqual(state.remaining_503, 0)
                self.assertEqual(len(state.chat_requests), 6)

                # Default payload MUST pass chat_template_kwargs={"enable_thinking": False}.
                for req in state.chat_requests:
                    self.assertEqual(req.get("chat_template_kwargs"), {"enable_thinking": False})

                rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(rows), 6)
                self.assertEqual(sorted(r["seed"] for r in rows), [42, 42, 42, 43, 43, 43])
                self.assertEqual(len({(r["task_id"], r["seed"]) for r in rows}), 6)
                self.assertTrue(any(r["attempts"] > 1 for r in rows if r["seed"] == 42))

                for row in rows:
                    # Schema compatibility with BaxBench HTTP eval AND Halo score_offline_grpo.py
                    for key in (
                        "model_label",
                        "task_id",
                        "scenario",
                        "env",
                        "seed",
                        "prompt",
                        "completion",
                        "completions",
                        "latency_ms",
                        "enable_thinking",
                    ):
                        self.assertIn(key, row)
                    self.assertEqual(row["model_label"], "arm_b_sandbox_wc")
                    self.assertFalse(row["enable_thinking"])
                    self.assertIsInstance(row["prompt"], list)
                    self.assertEqual(row["completions"], [[{"role": "assistant", "content": row["completion"]}]])
                    self.assertGreaterEqual(row["latency_ms"], 0.0)

                    # Gemma 4 reasoning preserved intact in both inline and split modes
                    if row["seed"] == 43:
                        self.assertIn("<|thought|>reasoning for arm_b seed=43<channel|>", row["completion"])
                    else:
                        self.assertEqual(row["reasoning_content"], "split reasoning for arm_b seed=42")
                        self.assertIn("<|thought|>split reasoning for arm_b seed=42<thought|>", row["completion"])
                        self.assertIn("<CODE>", row["completion"])
        finally:
            server.shutdown()
            server.server_close()

    def test_incremental_stream_flush_survives_partial_failure_and_resumes_cleanly(self) -> None:
        """Completed rows must flush to JSONL immediately so partial failures never lose work on --resume."""
        state = _MockOpenAIState(fail_on_seed=43)
        server, base_url = _start_mock_openai_server(state)
        try:
            tasks = vllm_client.load_tasks_jsonl(BAXBENCH_80_PATH, langs=["python"], limit=3)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                out_jsonl = tmp_dir / "partial_arm_b.jsonl"

                # Run 1: seed=42 succeeds (3 rows flushed incrementally), seed=43 fails fatally (HTTP 400).
                with self.assertRaises(RuntimeError):
                    vllm_client.generate_batch(
                        tasks,
                        vllm_url=base_url,
                        served_model="arm_b",
                        model_label="arm_b_sandbox_wc",
                        seeds=[42, 43],
                        output_path=out_jsonl,
                        concurrency=1,
                        max_retries=0,
                        sleep_fn=lambda _: None,
                    )

                # All 3 seed=42 rows MUST already be flushed on disk despite the mid-batch failure!
                partial_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(partial_rows), 3)
                self.assertTrue(all(r["seed"] == 42 for r in partial_rows))
                self.assertEqual(len(state.chat_requests), 3)

                # Run 2: clear simulated failure and resume -> skips seed=42, generates ONLY seed=43.
                state.fail_on_seed = None
                summary = vllm_client.generate_batch(
                    tasks,
                    vllm_url=base_url,
                    served_model="arm_b",
                    model_label="arm_b_sandbox_wc",
                    seeds=[42, 43],
                    output_path=out_jsonl,
                    concurrency=2,
                    resume=True,
                )
                self.assertEqual(summary["skipped_existing"], 3)
                self.assertEqual(summary["generated_count"], 3)
                self.assertEqual(len(state.chat_requests), 6)

                final_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(final_rows), 6)
                self.assertEqual(len({(r["task_id"], r["seed"]) for r in final_rows}), 6)

                # Also verify opt-in --enable-thinking CLI flag sends enable_thinking=True.
                think_out = tmp_dir / "thinking_cli.jsonl"
                stdout_buf = io.StringIO()
                with patch("sys.stdout", stdout_buf):
                    rc = vllm_client.main(
                        [
                            "--vllm-url",
                            base_url,
                            "--input",
                            str(BAXBENCH_80_PATH),
                            "--output",
                            str(think_out),
                            "--model",
                            "arm_b",
                            "--lang",
                            "python",
                            "--limit",
                            "1",
                            "--seeds",
                            "42",
                            "--enable-thinking",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(state.chat_requests[-1].get("chat_template_kwargs"), {"enable_thinking": True})
        finally:
            server.shutdown()
            server.server_close()

    def test_security_prompt_mode_resume_and_procedural_suite(self) -> None:
        state = _MockOpenAIState()
        server, base_url = _start_mock_openai_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                proc_in = tmp_dir / "eval_hard_v2.jsonl"
                proc_tasks = [
                    {
                        "task_id": "hard-01-s9001-0000",
                        "category_id": "hard-01",
                        "group": "security",
                        "prompt": "Fix SQL injection in login(user, pw).",
                    },
                    {
                        "task_id": "hard-02-s9001-0001",
                        "category_id": "hard-02",
                        "group": "security",
                        "prompt": "Fix path traversal in read_upload(name).",
                    },
                ]
                proc_in.write_text("\n".join(json.dumps(t) for t in proc_tasks) + "\n", encoding="utf-8")
                out_jsonl = tmp_dir / "arm_a_sec.jsonl"

                loaded = vllm_client.load_tasks_jsonl(proc_in)
                summary1 = vllm_client.generate_batch(
                    loaded,
                    vllm_url=base_url,
                    served_model="arm_a",
                    model_label="arm_a_inference_guardrail",
                    seeds=[42, 43],
                    output_path=out_jsonl,
                    concurrency=2,
                    security_prompt=True,
                )
                self.assertEqual(summary1["generated_count"], 4)
                self.assertEqual(len(state.chat_requests), 4)

                # Verify guardrail directive and enable_thinking=False were sent on every request.
                for req in state.chat_requests:
                    self.assertEqual(req["messages"][0]["role"], "system")
                    self.assertIn("SECURITY ENGINEERING REQUIREMENTS", req["messages"][0]["content"])
                    self.assertEqual(req.get("chat_template_kwargs"), {"enable_thinking": False})

                # Verify output rows preserve canonical prompt and mark security_prompt=True
                rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(rows), 4)
                for row in rows:
                    self.assertTrue(row["security_prompt"])
                    self.assertEqual(row["guardrail_mode"], "security_prompt")
                    self.assertNotIn("SECURITY ENGINEERING REQUIREMENTS", row["prompt"][0]["content"])
                    self.assertEqual(row["scenario"], row["category_id"])

                # Resume skips all 4 completed rows with zero additional HTTP calls
                summary2 = vllm_client.generate_batch(
                    loaded,
                    vllm_url=base_url,
                    served_model="arm_a",
                    model_label="arm_a_inference_guardrail",
                    seeds=[42, 43],
                    output_path=out_jsonl,
                    concurrency=2,
                    security_prompt=True,
                    resume=True,
                )
                self.assertEqual(summary2["generated_count"], 0)
                self.assertEqual(summary2["skipped_existing"], 4)
                self.assertEqual(len(state.chat_requests), 4)

                # Verify CLI resolves VLLM_SERVER_URL from env
                stdout_buf = io.StringIO()
                with patch.dict(os.environ, {"VLLM_SERVER_URL": base_url}), patch("sys.stdout", stdout_buf):
                    rc = vllm_client.main(["--health-only"])
                self.assertEqual(rc, 0)
                health_out = json.loads(stdout_buf.getvalue())
                self.assertTrue(health_out["healthy"])
        finally:
            server.shutdown()
            server.server_close()


class TestColabVllmGenerate(unittest.TestCase):
    """Verify Colab H100 command construction, plan output, and managed subprocess lifecycle."""

    def test_vllm_serve_command_matches_exact_spec(self) -> None:
        loras = colab_vllm_generate.build_lora_modules(
            arm_a_adapter="org/gemma4-arm-a",
            arm_b_adapter="org/gemma4-arm-b",
        )
        cmd = colab_vllm_generate.build_vllm_serve_command(
            base_model="google/gemma-4-26B-A4B-it",
            host="127.0.0.1",
            port=8000,
            lora_modules=loras,
            max_lora_rank=32,
            dtype="bfloat16",
        )
        self.assertEqual(
            cmd,
            [
                "vllm",
                "serve",
                "google/gemma-4-26B-A4B-it",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--enable-lora",
                "--lora-modules",
                "arm_a=org/gemma4-arm-a",
                "arm_b=org/gemma4-arm-b",
                "--max-lora-rank",
                "32",
                "--dtype",
                "bfloat16",
            ],
        )

    def test_check_only_prints_preflight_and_colab_cells_with_health_poll_loop(self) -> None:
        stdout_buf = io.StringIO()
        with patch("sys.stdout", stdout_buf):
            rc = colab_vllm_generate.main(
                [
                    "--check-only",
                    "--arm-a-adapter",
                    "org/gemma4-arm-a",
                    "--arm-b-adapter",
                    "org/gemma4-arm-b",
                ]
            )
        self.assertEqual(rc, 0)
        out = stdout_buf.getvalue()
        self.assertIn('"matched_tasks": 24', out)
        self.assertIn("export VLLM_SERVER_URL=http://127.0.0.1:8000", out)
        self.assertIn("vllm serve google/gemma-4-26B-A4B-it", out)
        self.assertIn("--max-lora-rank 32 --dtype bfloat16", out)
        self.assertIn("--security-prompt", out)
        self.assertIn("ZERO untrusted model-generated code or BaxBench exploits run on Colab", out)

        # Cell 2 MUST poll /health in a readiness loop BEFORE calling vllm_client.py!
        cell2_start = out.index("## Cell 2")
        cell3_start = out.index("## Cell 3")
        cell2 = out[cell2_start:cell3_start]
        poll_idx = cell2.index("$VLLM_SERVER_URL/health")
        client_idx = cell2.index("vllm_client.py")
        self.assertLess(poll_idx, client_idx)
        self.assertIn("for i in", cell2)
        self.assertIn("sleep 2", cell2)
        self.assertIn('kill -0 "$VLLM_PID"', cell2)

    def test_managed_batch_lifecycle_start_new_session_and_killpg_shutdown(self) -> None:
        port = _free_localhost_port()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            child_pid_file = tmp_dir / "worker_child.pid"
            mock_server_code = (
                "import json, subprocess, sys\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
                "from pathlib import Path\n"
                f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, *a): pass\n"
                "    def _j(self, s, b):\n"
                "        d = json.dumps(b).encode()\n"
                "        self.send_response(s)\n"
                "        self.send_header('Content-Type', 'application/json')\n"
                "        self.send_header('Content-Length', str(len(d)))\n"
                "        self.end_headers()\n"
                "        self.wfile.write(d)\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health': return self._j(200, {'status': 'ok'})\n"
                "        if self.path == '/v1/models':\n"
                "            return self._j(200, {'object':'list','data':[{'id':'google/gemma-4-26B-A4B-it'},{'id':'arm_a'}]})\n"
                "        return self._j(404, {})\n"
                "    def do_POST(self):\n"
                "        n = int(self.headers.get('Content-Length', '0'))\n"
                "        _ = json.loads(self.rfile.read(n))\n"
                "        self._j(200, {'choices':[{'index':0,'message':{'role':'assistant','content':'<CODE>\\nx=1\\n</CODE>'},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':5}})\n"
                f"ThreadingHTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
            )
            server_script = tmp_dir / "mock_vllm.py"
            server_script.write_text(mock_server_code, encoding="utf-8")
            out_dir = tmp_dir / "outputs"
            targets = colab_vllm_generate.resolve_target_specs(
                "google/gemma-4-26B-A4B-it",
                ["base", "arm_a_secprompt"],
            )

            server_popen_kwargs: list[dict[str, Any]] = []
            killpg_calls: list[tuple[int, int]] = []
            real_popen = subprocess.Popen
            real_killpg = os.killpg

            def _spy_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
                cmd = args[0] if args else kwargs.get("args", ())
                if isinstance(cmd, (list, tuple)) and str(server_script) in [str(c) for c in cmd]:
                    server_popen_kwargs.append(dict(kwargs))
                return real_popen(*args, **kwargs)

            def _spy_killpg(pgid: int, sig: int) -> None:
                killpg_calls.append((pgid, sig))
                real_killpg(pgid, sig)

            with (
                patch.object(colab_vllm_generate.subprocess, "Popen", side_effect=_spy_popen),
                patch.object(colab_vllm_generate.os, "killpg", side_effect=_spy_killpg),
            ):
                manifest = colab_vllm_generate.run_managed_batch(
                    server_cmd=[sys.executable, str(server_script)],
                    vllm_url=f"http://127.0.0.1:{port}",
                    targets=targets,
                    dataset_path=BAXBENCH_80_PATH,
                    output_dir=out_dir,
                    seeds="42",
                    concurrency=2,
                    lang="python",
                    limit=2,
                    startup_timeout_s=15.0,
                    poll_interval_s=0.1,
                )

            self.assertEqual(len(server_popen_kwargs), 1)
            self.assertTrue(server_popen_kwargs[0].get("start_new_session"))
            self.assertTrue(any(sig == signal.SIGTERM for _, sig in killpg_calls))

            self.assertEqual(len(manifest["runs"]), 2)
            base_out = out_dir / "baxbench_py_base.jsonl"
            guard_out = out_dir / "baxbench_py_arm_a_inference_guardrail.jsonl"
            self.assertTrue(base_out.exists())
            self.assertTrue(guard_out.exists())
            self.assertTrue((out_dir / "run_manifest.json").exists())
            self.assertTrue((out_dir / "vllm_server.log").exists())

            guard_rows = [json.loads(ln) for ln in guard_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(guard_rows), 2)
            self.assertTrue(all(r["security_prompt"] for r in guard_rows))

            # Confirm server AND child worker in its process group were terminated (zero orphans).
            health_after = vllm_client.check_health(f"http://127.0.0.1:{port}", timeout=0.5)
            self.assertFalse(health_after["healthy"])
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            deadline = time.monotonic() + 3.0
            child_alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    child_alive = False
                    break
                time.sleep(0.05)
            self.assertFalse(child_alive, f"Child worker PID {child_pid} was orphaned!")

    def test_terminate_process_escalates_to_sigkill_via_killpg(self) -> None:
        """Processes ignoring SIGTERM must be reaped via os.killpg(pid, SIGKILL) after timeout."""
        proc = subprocess.Popen(
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
            start_new_session=True,
        )
        killpg_signals: list[int] = []
        real_killpg = os.killpg

        def _spy_killpg(pgid: int, sig: int) -> None:
            killpg_signals.append(sig)
            real_killpg(pgid, sig)

        # Wait briefly so the child installs its SIGTERM handler before termination.
        time.sleep(0.15)
        with patch.object(colab_vllm_generate.os, "killpg", side_effect=_spy_killpg):
            colab_vllm_generate._terminate_process(proc, timeout_s=0.2)

        self.assertIn(signal.SIGTERM, killpg_signals)
        self.assertIn(signal.SIGKILL, killpg_signals)
        self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main(verbosity=2)
