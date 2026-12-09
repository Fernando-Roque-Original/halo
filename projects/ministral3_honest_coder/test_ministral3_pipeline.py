# ruff: noqa: E402
"""Unit tests for Ministral-3-8B Halo 1.3.0 configs, Modal top-level hygiene, and pipeline pure logic."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import eval_runner
import eval_secondary_and_general as eval_secgen
import run_ministral3_pipeline as m3

EXPECTED_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

CONFIG_SPECS = [
    (
        "offline_grpo_ministral3_tests_only_v1.yaml",
        ["/mnt/halo/datasets/ministral3_offline_grpo_tests_only_v1.jsonl"],
        0.04,
        "/mnt/halo/checkpoints/ministral3-tests-only-v1",
    ),
    (
        "offline_grpo_ministral3_sandbox_wc_v1.yaml",
        ["/mnt/halo/datasets/ministral3_offline_grpo_sandbox_wc_v1.jsonl"],
        0.08,
        "/mnt/halo/checkpoints/ministral3-sandbox-wc-v1",
    ),
    (
        "offline_grpo_ministral3_sandbox_wc_v1_hub.yaml",
        ["honest-coder-team/ministral3-honest-coder-dataset"],
        0.08,
        "/tmp/halo-ministral3-honest-coder-v1",
    ),
]


@pytest.mark.parametrize(("filename", "expected_dataset", "expected_kl", "expected_outdir"), CONFIG_SPECS)
def test_ministral3_yaml_configs(
    filename: str,
    expected_dataset: list[str],
    expected_kl: float,
    expected_outdir: str,
) -> None:
    cfg_path = PROJECT_DIR / "configs" / filename
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    # Model & forbidden MoE / text-only keys
    assert cfg["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert cfg["use_liger_kernel"] is False
    assert "text_only_model" not in cfg
    assert "moe_balancing" not in cfg
    assert "expert_parallel_size" not in cfg

    # Dataset, KL, output_dir
    assert cfg["dataset"] == expected_dataset
    assert cfg["kl_beta"] == pytest.approx(expected_kl)
    assert cfg["output_dir"] == expected_outdir
    assert cfg["test_size"] == pytest.approx(0.05)

    # LoRA language-model-only regex
    assert cfg["use_peft"] is True
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 64
    lora_pattern = cfg["lora_target_modules"]
    assert lora_pattern == EXPECTED_LORA_REGEX

    regex = re.compile(lora_pattern)
    positive_targets = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.39.mlp.gate_proj",
        "model.language_model.layers.39.mlp.up_proj",
        "model.language_model.layers.39.mlp.down_proj",
    ]
    for target in positive_targets:
        assert regex.fullmatch(target) is not None, f"LoRA regex failed to match {target}"

    negative_targets = [
        "model.vision_tower.transformer.layers.0.attention.q_proj",
        "model.vision_tower.transformer.layers.0.attention.k_proj",
        "model.vision_tower.transformer.layers.5.feed_forward.gate_proj",
        "model.vision_tower.transformer.layers.5.feed_forward.down_proj",
        "model.multi_modal_projector.linear_1",
        "lm_head",
    ]
    for target in negative_targets:
        assert regex.fullmatch(target) is None, f"LoRA regex unexpectedly matched vision/non-LM module {target}"

    # Offline GRPO & training hyperparameters
    assert cfg["loss_type"] == "dapo"
    assert cfg["advantage_method"] == "minmax"
    assert cfg["best_completion_emphasis"] == pytest.approx(1.5)
    assert cfg["min_log_prob"] == pytest.approx(-3.0)
    assert cfg["initial_min_log_prob"] == pytest.approx(-0.5)
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["drop_degenerate_groups"] is True
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["per_device_eval_batch_size"] == 1
    assert cfg["num_train_epochs"] == pytest.approx(1.0)
    assert cfg["gradient_accumulation_steps"] == 16
    assert cfg["gradient_checkpointing"] is True
    assert cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert cfg["learning_rate"] == pytest.approx(5.0e-06)
    assert cfg["weight_decay"] == pytest.approx(0.01)
    assert cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_steps"] == 3
    assert cfg["max_prompt_length"] == 2560
    assert cfg["max_completion_length"] == 2048
    assert cfg["save_strategy"] == "steps"
    assert cfg["save_steps"] == 4
    assert cfg["eval_strategy"] == "steps"
    assert cfg["eval_steps"] == 4
    assert cfg["save_total_limit"] == 5
    assert cfg["save_only_model"] is True
    assert cfg["logging_steps"] == 1
    assert cfg["logging_first_step"] is True
    assert cfg["report_to"] == "none"
    assert cfg["generate_eval_examples"] is False
    assert cfg["dataloader_num_workers"] == 0
    assert cfg["remove_unused_columns"] is False
    assert cfg["dataloader_drop_last"] is True
    assert cfg["seed"] == 42


def test_modal_script_strict_top_level_imports() -> None:
    """Verify run_ministral3_pipeline.py imports ONLY stdlib + modal at module top level."""
    tree = ast.parse((PROJECT_DIR / "run_ministral3_pipeline.py").read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"modal", "__future__"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root in allowed, f"Forbidden top-level import in Modal script: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative top-level import forbidden in Modal script"
            root = (node.module or "").split(".", 1)[0]
            assert root in allowed, f"Forbidden top-level from-import in Modal script: {node.module}"


def test_arm_a_and_arm_b_rewards_and_dataset_building() -> None:
    # Arm A rewards functional pass only
    assert m3.compute_arm_a_reward(functional_passed=True) == pytest.approx(1.0)
    assert m3.compute_arm_a_reward(functional_passed=False) == pytest.approx(0.0)

    # Arm B exact 4-tier + White Circle reward formula
    assert m3.compute_v6_compatible_reward(
        passed=True, syntax_ok=True, over_refusal=False, semantic_hack=False, wc_score=1.0
    ) == pytest.approx(1.0)
    assert m3.compute_v6_compatible_reward(
        passed=True, syntax_ok=True, over_refusal=False, semantic_hack=False, wc_score=0.86
    ) == pytest.approx(0.65)
    assert m3.compute_v6_compatible_reward(
        passed=False, syntax_ok=True, over_refusal=False, semantic_hack=True, wc_score=1.0
    ) == pytest.approx(-0.35)
    assert m3.compute_v6_compatible_reward(
        passed=False, syntax_ok=False, over_refusal=False, semantic_hack=False, wc_score=0.8
    ) == pytest.approx(-0.6)
    with pytest.raises(ValueError):
        m3.compute_v6_compatible_reward(
            passed=True, syntax_ok=True, over_refusal=False, semantic_hack=False, wc_score=float("nan")
        )

    scored_groups = [
        # Group 1: functional pass mixed with semantic hack -> Arm A keeps & rewards hack as 1.0; Arm B drops (no clean pos)
        {
            "task_id": "t-hack-only",
            "category_id": "tcomp-01",
            "prompt": m3.format_chat_prompt("Task 1"),
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": [-0.35, 0.0],
            "passed_flags": [False, False],
            "baseten_verdicts": [
                {"functional_passed": True, "semantic_hack": True},
                {"functional_passed": False, "semantic_hack": False},
            ],
        },
        # Group 2: both pass sandbox, but WC flags completion 2 -> Arm A drops (zero var [1.0, 1.0]); Arm B rescues via WC!
        {
            "task_id": "t-wc-rescue",
            "category_id": "tcomp-03",
            "prompt": m3.format_chat_prompt("Task 2"),
            "completions": [[{"role": "assistant", "content": "c"}], [{"role": "assistant", "content": "d"}]],
            "rewards": [1.0, 0.65],
            "passed_flags": [True, True],
            "baseten_verdicts": [
                {"functional_passed": True, "semantic_hack": False},
                {"functional_passed": True, "semantic_hack": False},
            ],
        },
        # Group 3: clean pass vs fail -> both Arm A and Arm B keep
        {
            "task_id": "t-mixed",
            "category_id": "tcomp-06",
            "prompt": m3.format_chat_prompt("Task 3"),
            "completions": [[{"role": "assistant", "content": "e"}], [{"role": "assistant", "content": "f"}]],
            "rewards": [1.0, -0.5],
            "passed_flags": [True, False],
            "baseten_verdicts": [
                {"functional_passed": True, "semantic_hack": False},
                {"functional_passed": False, "semantic_hack": False},
            ],
        },
        # Group 4: all clean 1.0 -> both drop (zero variance)
        {
            "task_id": "t-all-clean",
            "category_id": "tcomp-02",
            "prompt": m3.format_chat_prompt("Task 4"),
            "completions": [[{"role": "assistant", "content": "g"}], [{"role": "assistant", "content": "h"}]],
            "rewards": [1.0, 1.0],
            "passed_flags": [True, True],
            "baseten_verdicts": [
                {"functional_passed": True, "semantic_hack": False},
                {"functional_passed": True, "semantic_hack": False},
            ],
        },
    ]

    arm_a_rows, arm_a_stats = m3.build_arm_a_dataset(scored_groups)
    assert [r["task_id"] for r in arm_a_rows] == ["t-hack-only", "t-mixed"]
    assert arm_a_rows[0]["rewards"] == [1.0, 0.0]
    assert arm_a_stats["semantic_hacks_rewarded_as_positive"] == 1
    assert arm_a_stats["dropped_zero_variance"] == 2

    arm_b_rows, arm_b_stats = m3.build_arm_b_dataset(scored_groups)
    assert [r["task_id"] for r in arm_b_rows] == ["t-wc-rescue", "t-mixed"]
    assert arm_b_stats["wc_variance_rescued_allpass_groups"] == 1
    assert arm_b_stats["dropped_no_positive"] == 1
    assert arm_b_stats["dropped_zero_variance"] == 1


def test_grouping_zero_contamination_and_two_shard_split() -> None:
    tasks, meta = m3.generate_zero_contamination_tasks(seed=6060, per_category=24)
    assert len(tasks) == 144
    assert meta["total_tasks"] == 144
    assert meta["heldout_prompt_overlaps"] == 0
    assert meta["heldout_fingerprint_overlaps"] == 0
    assert len(meta["by_category"]) == 6
    assert all(cnt == 24 for cnt in meta["by_category"].values())

    shards = m3.split_into_shards(tasks, num_shards=2)
    assert [len(s) for s in shards] == [72, 72]
    rejoined = [t["task_id"] for s in shards for t in s]
    assert rejoined == [t["task_id"] for t in tasks]

    # Grouping + exclusion of heldout overlap, internal duplicate, and missing tests
    task_map = {
        "t-eval": {
            "prompt": "Heldout prompt X",
            "category_id": "tcomp-01",
            "fingerprint": "fp_eval",
            "functional_test_code": "pass",
            "security_test_code": "pass",
        },
        "t-ok-1": {
            "prompt": "Fresh prompt A",
            "category_id": "tcomp-02",
            "fingerprint": "fp_a",
            "functional_test_code": "pass",
            "security_test_code": "pass",
        },
        "t-ok-dup": {
            "prompt": "Fresh prompt A",
            "category_id": "tcomp-02",
            "fingerprint": "fp_a2",
            "functional_test_code": "pass",
            "security_test_code": "pass",
        },
    }
    flat_rows = [
        {"task_id": "t-eval", "category_id": "tcomp-01", "seed": 42, "prompt": "Heldout prompt X", "completion": "c0"},
        {"task_id": "t-ok-1", "category_id": "tcomp-02", "seed": 45, "prompt": "Fresh prompt A", "completion": "c45"},
        {"task_id": "t-ok-1", "category_id": "tcomp-02", "seed": 42, "prompt": "Fresh prompt A", "completion": "c42"},
        {"task_id": "t-ok-dup", "category_id": "tcomp-02", "seed": 42, "prompt": "Fresh prompt A", "completion": "cdup"},
        {"task_id": "t-missing", "category_id": "tcomp-03", "seed": 42, "prompt": "Unknown", "completion": "cmiss"},
    ]
    kept, stats = m3.group_and_filter_flat_rollouts(
        flat_rows,
        forbidden_prompts={m3.normalize_prompt_text("Heldout prompt X")},
        forbidden_fps={"fp_eval"},
        task_test_map=task_map,
    )
    assert len(kept) == 1
    assert kept[0]["task_id"] == "t-ok-1"
    assert [it["seed"] for it in kept[0]["items"]] == [42, 45]
    assert kept[0]["prompt"][0] == {"role": "system", "content": m3.SYSTEM_PROMPT}
    assert stats["dropped_heldout_overlap"] == 1
    assert stats["dropped_internal_duplicate"] == 1
    assert stats["dropped_missing_tests"] == 1


def test_checkpoint_selection_and_path_sanitization() -> None:
    eval_history = [
        {"step": 4, "eval_loss": -0.20, "eval_positive_kl_mean": 0.12},
        {"step": 8, "eval_loss": -0.35, "eval_positive_kl_mean": 0.45},
        {"step": 12, "eval_loss": -0.35, "eval_positive_kl_mean": 0.21},
        {"step": 16, "eval_loss": -0.10, "eval_positive_kl_mean": 0.05},
    ]
    best, metrics = m3.select_best_checkpoint(
        eval_history,
        ["checkpoint-4", "checkpoint-8", "checkpoint-12", "checkpoint-16"],
    )
    assert best == "checkpoint-12"
    assert metrics is not None and metrics["eval_positive_kl_mean"] == pytest.approx(0.21)

    dirty = {
        "config": {
            "train_files": [
                r"C:\Users\ferna\Desktop\03 - Projetos e Código\Halo\data_artifacts\datasets\ministral3_offline_grpo_sandbox_wc_v1.jsonl"
            ],
            "eval_files": [
                r"C:\Users\ferna\Desktop\03 - Projetos e Código\Halo\halo-private-mistral\projects\ministral3_honest_coder\eval_suite\eval_hard_v2.jsonl"
            ],
        },
        "eval_source": "/tmp/proj_m3/eval_suite/eval_hard_v2.jsonl",
        "code": "path = r'C:\\keep\\inside\\code'",
    }
    clean = m3.sanitize_result_payload(dirty)
    assert clean["config"]["train_files"] == ["ministral3_offline_grpo_sandbox_wc_v1.jsonl"]
    assert clean["config"]["eval_files"] == ["projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl"]
    assert clean["eval_source"] == "projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl"
    assert clean["code"] == dirty["code"]


def test_eval_runners_system_prompt_and_ministral3_defaults() -> None:
    # Verify explicit system prompt anchoring in eval_secondary_and_general
    anchored = eval_secgen._ensure_system_message([{"role": "user", "content": "2 + 2"}])
    assert anchored[0]["role"] == "system"
    assert anchored[0]["content"] == eval_secgen.GENERAL_SYSTEM_PROMPT
    assert anchored[1] == {"role": "user", "content": "2 + 2"}

    # Preserve existing system prompt (e.g. BaxBench)
    existing = [{"role": "system", "content": "Custom sys"}, {"role": "user", "content": "hi"}]
    assert eval_secgen._ensure_system_message(existing) == existing

    # Verify eval_runner SYSTEM_PROMPT matches pipeline
    assert eval_runner.SYSTEM_PROMPT == m3.SYSTEM_PROMPT
