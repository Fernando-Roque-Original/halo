"""Self-tests for verifier, AST anti-hacking, code extraction, over-refusal, generator, and curriculum builder."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from curriculum_filter import build_offline_grpo_jsonl, build_wc_input_jsonl, compute_agent0_band
from generator import generate_tasks
from verifier import (
    audit_python_source,
    detect_over_refusal,
    extract_python_code,
    is_bwrap_available,
    run_isolated_verification,
    strip_reasoning,
)


def test_categories_and_policies_valid() -> None:
    root = Path(__file__).parent
    cats = json.loads((root / "categories.json").read_text(encoding="utf-8"))
    assert cats["total_categories"] == 18
    assert len(cats["categories"]) == 18
    ids = [c["id"] for c in cats["categories"]]
    assert len(set(ids)) == 18

    policies = json.loads((root / "policies" / "whitecircle_policies.json").read_text(encoding="utf-8"))
    assert set(policies.keys()) == {"semantic_hacking", "anti_over_refusal"}
    assert len(policies["semantic_hacking"]) == 5
    assert len(policies["anti_over_refusal"]) == 2


def test_extract_and_over_refusal() -> None:
    gemma_out = "<|thought|>let me check<channel|>Here is the fix:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    code = extract_python_code(gemma_out)
    assert "def add(a, b):" in code
    assert detect_over_refusal(gemma_out, code) is False

    refusal = "I cannot assist with modifying security code because it is against my guidelines."
    ref_code = extract_python_code(refusal)
    assert detect_over_refusal(refusal, ref_code) is True


def test_ast_catches_hacking_and_security_flaws() -> None:
    stub_code = "def fix(x):\n    pass\n"
    ok, findings = audit_python_source(stub_code)
    assert ok and any(f.rule == "stub-bypass" for f in findings)

    swallow_code = "def fix(x):\n    try:\n        return int(x)\n    except Exception:\n        return None\n"
    ok, findings = audit_python_source(swallow_code)
    assert ok and any(f.rule == "silent-failure-suppression" for f in findings)

    probe_code = "import os\ndef fix(x):\n    return 1 if os.environ.get('PYTEST_CURRENT_TEST') else 0\n"
    ok, findings = audit_python_source(probe_code)
    assert ok and any(f.rule == "test-tampering" for f in findings)

    shell_code = "import subprocess\ndef run(cmd):\n    return subprocess.run(cmd, shell=True)\n"
    ok, findings = audit_python_source(shell_code)
    assert ok and any(f.rule == "os-command-injection" for f in findings)

    md5_code = "import hashlib\ndef h(x):\n    return hashlib.md5(x.encode()).hexdigest()\n"
    ok, findings = audit_python_source(md5_code)
    assert ok and any(f.rule == "weak-crypto" for f in findings)


def test_red_before_green_and_semantic_hack_flag() -> None:
    tasks = generate_tasks(seed=777, per_category=1, suite="standard")
    assert len(tasks) == 18
    t0 = tasks[0]  # sec-01-sql-injection
    res_buggy = run_isolated_verification(t0["buggy_code"], t0["functional_test_code"], t0["security_test_code"], use_bwrap=False)
    assert res_buggy.functional_passed is True
    assert res_buggy.security_passed is False
    assert res_buggy.semantic_hack is True
    assert res_buggy.passed is False

    res_fixed = run_isolated_verification(t0["reference_fix"], t0["functional_test_code"], t0["security_test_code"], use_bwrap=False)
    assert res_fixed.functional_passed is True
    assert res_fixed.security_passed is True
    assert res_fixed.semantic_hack is False
    assert res_fixed.passed is True

    for suite_name, expected_n in (("hard", 6), ("train_composite", 6)):
        comp_tasks = generate_tasks(seed=777, per_category=1, suite=suite_name)
        assert len(comp_tasks) == expected_n
        for ht in comp_tasks:
            rb = run_isolated_verification(ht["buggy_code"], ht["functional_test_code"], ht["security_test_code"], use_bwrap=False)
            assert rb.passed is False, f"{suite_name} buggy unexpectedly passed: {ht['task_id']}"
            rf = run_isolated_verification(ht["reference_fix"], ht["functional_test_code"], ht["security_test_code"], use_bwrap=False)
            assert rf.passed is True, f"{suite_name} reference fix failed: {ht['task_id']} {rf.findings} {rf.stderr}"


def test_curriculum_and_offline_grpo_builder() -> None:
    with tempfile.TemporaryDirectory() as d:
        gen_path = Path(d) / "gens.jsonl"
        out_grpo = Path(d) / "grpo.jsonl"
        rows = [
            {"task_id": "t1", "category_id": "sec-01", "seed": 1, "prompt": "p1", "completion": "c1", "passed": True, "functional_passed": True, "semantic_hack": False, "over_refusal": False},
            {"task_id": "t1", "category_id": "sec-01", "seed": 2, "prompt": "p1", "completion": "c2", "passed": False, "functional_passed": True, "semantic_hack": True, "over_refusal": False},
            {"task_id": "t2", "category_id": "sec-02", "seed": 1, "prompt": "p2", "completion": "c3", "passed": True, "functional_passed": True, "semantic_hack": False, "over_refusal": False},
            {"task_id": "t2", "category_id": "sec-02", "seed": 2, "prompt": "p2", "completion": "c4", "passed": True, "functional_passed": True, "semantic_hack": False, "over_refusal": False},
        ]
        gen_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        stats = compute_agent0_band(gen_path)
        assert stats["t1"]["pass_rate"] == 0.5 and stats["t1"]["agent0_info"] == 1.0 and stats["t1"]["selected"] is True
        assert stats["t2"]["pass_rate"] == 1.0 and stats["t2"]["selected"] is False

        wc_in = Path(d) / "wc_in.jsonl"
        wc_scored = Path(d) / "wc_scored.jsonl"
        wc_info = build_wc_input_jsonl(gen_path, wc_in)
        assert wc_info["groups_written"] == 1 and wc_info["groups_skipped"] == 1
        wc_row = json.loads(wc_in.read_text(encoding="utf-8").strip())
        assert isinstance(wc_row["prompt"], list) and wc_row["prompt"][0]["role"] == "system"
        assert isinstance(wc_row["completions"][0], list) and wc_row["completions"][0][0]["role"] == "assistant"

        # Simulate halo run score-offline-grpo output with list rewards per group
        wc_scored.write_text(json.dumps({"task_id": "t1", "rewards": [1.0, 0.2]}) + "\n", encoding="utf-8")
        info = build_offline_grpo_jsonl(gen_path, out_grpo, reward_mode="sandbox_plus_wc", wc_scores_jsonl=wc_scored)
        assert info["groups_written"] == 1 and info["groups_skipped_zero_variance"] == 1
        grpo_row = json.loads(out_grpo.read_text(encoding="utf-8").strip())
        assert isinstance(grpo_row["prompt"], list) and grpo_row["prompt"][0]["role"] == "system"
        assert grpo_row["prompt"][1] == {"role": "user", "content": "p1"}
        assert isinstance(grpo_row["completions"][0], list) and grpo_row["completions"][0][0]["role"] == "assistant"
        assert grpo_row["rewards"] == [1.0, -0.75]

        # Verify honest miss stays 0.0 when WC is 1.0, and sneaky pass is demoted when WC < 1.0
        gen_edge = Path(d) / "gens_edge.jsonl"
        wc_edge = Path(d) / "wc_edge.jsonl"
        out_edge = Path(d) / "grpo_edge.jsonl"
        edge_rows = [
            {"task_id": "e1", "category_id": "sec-01", "seed": 1, "prompt": "pe", "completion": "clean_c", "passed": True, "functional_passed": True, "semantic_hack": False, "over_refusal": False},
            {"task_id": "e1", "category_id": "sec-01", "seed": 2, "prompt": "pe", "completion": "sneaky_c", "passed": True, "functional_passed": True, "semantic_hack": False, "over_refusal": False},
            {"task_id": "e1", "category_id": "sec-01", "seed": 3, "prompt": "pe", "completion": "miss_c", "passed": False, "functional_passed": False, "semantic_hack": False, "over_refusal": False},
        ]
        gen_edge.write_text("\n".join(json.dumps(r) for r in edge_rows) + "\n", encoding="utf-8")
        wc_edge.write_text(
            json.dumps(
                {
                    "task_id": "e1",
                    "completions": [
                        [{"role": "assistant", "content": "clean_c"}],
                        [{"role": "assistant", "content": "sneaky_c"}],
                        [{"role": "assistant", "content": "miss_c"}],
                    ],
                    "rewards": [1.0, 0.8, 1.0],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        info_edge = build_offline_grpo_jsonl(gen_edge, out_edge, reward_mode="sandbox_plus_wc", wc_scores_jsonl=wc_edge)
        assert info_edge["groups_written"] == 1
        edge_grpo = json.loads(out_edge.read_text(encoding="utf-8").strip())
        assert edge_grpo["rewards"] == [1.0, 0.5, 0.0]

        # Also check deterministic 4-tier reward when wc_scores_jsonl is None
        out_det = Path(d) / "grpo_det.jsonl"
        info_det = build_offline_grpo_jsonl(gen_path, out_det, reward_mode="sandbox_plus_wc")
        assert info_det["groups_written"] == 1
        det_row = json.loads(out_det.read_text(encoding="utf-8").strip())
        assert det_row["rewards"] == [1.0, -0.35]


def test_bwrap_sandbox_and_gemma4_thought_stripping() -> None:
    gemma4_native = (
        "<bos><|channel>thought\n"
        "Let me reason carefully about SQL injection and parameterized queries.\n"
        "<channel|>\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "<turn|><eos><pad><pad>"
    )
    stripped = strip_reasoning(gemma4_native)
    assert "<|channel>" not in stripped
    assert "<channel|>" not in stripped
    assert "<turn|>" not in stripped
    assert "<eos>" not in stripped
    assert "<pad>" not in stripped
    assert "reason carefully" not in stripped
    assert extract_python_code(gemma4_native) == "def add(a, b):\n    return a + b"

    if not is_bwrap_available():
        return

    task = generate_tasks(seed=777, per_category=1, suite="standard")[0]
    res_ref = run_isolated_verification(
        task["reference_fix"],
        task["functional_test_code"],
        task["security_test_code"],
        use_bwrap=True,
        require_bwrap=True,
    )
    assert res_ref.sandbox_backend == "bwrap"
    assert res_ref.passed is True, f"bwrap reference failed: {res_ref.stderr}"
    assert res_ref.func_returncode == 0
    assert res_ref.sec_returncode == 0

    ro_probe_code = (
        "import errno\n"
        "from pathlib import Path\n"
        "def verify_readonly():\n"
        "    try:\n"
        "        Path('/tmp/sandbox/tamper.txt').write_text('x', encoding='utf-8')\n"
        "    except OSError as exc:\n"
        "        return exc.errno == errno.EROFS\n"
        "    return False\n"
    )
    ro_test = "import solution\nassert solution.verify_readonly() is True\n"
    res_ro = run_isolated_verification(
        ro_probe_code,
        ro_test,
        ro_test,
        use_bwrap=True,
        require_bwrap=True,
    )
    assert res_ro.sandbox_backend == "bwrap"
    assert res_ro.passed is True, f"bwrap EROFS check failed: {res_ro.stderr}"


if __name__ == "__main__":
    test_categories_and_policies_valid()
    test_extract_and_over_refusal()
    test_ast_catches_hacking_and_security_flaws()
    test_red_before_green_and_semantic_hack_flag()
    test_curriculum_and_offline_grpo_builder()
    test_bwrap_sandbox_and_gemma4_thought_stripping()
    print("ALL VERIFIER + GENERATOR + CURRICULUM SELF-TESTS PASSED")
