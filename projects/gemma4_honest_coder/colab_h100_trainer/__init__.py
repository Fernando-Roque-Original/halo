"""Turnkey Google Colab 1x H100 (80GB) Offline GRPO training & evaluation package for Gemma 4 26B-A4B."""

from __future__ import annotations

from .colab_h100_trainer import OfflineGRPOTrainer, TrainConfig, load_train_config
from .grpo_math import (
    KL_LOGRATIO_CLAMP,
    collate_offline_grpo_batch,
    compute_advantages,
    compute_dapo_step_denominator,
    compute_offline_grpo_loss,
    compute_offline_grpo_per_token_loss,
    drop_degenerate_groups,
    dual_chunked_logprobs,
    scheduled_min_log_prob,
    tokenize_and_pack_group,
)
from .model_and_vram import (
    estimate_h100_vram_gib,
    extract_text_backbone_and_head,
    load_gemma4_for_inference,
    load_gemma4_for_training,
    patch_sdpa_for_wide_heads,
    resolve_gemma4_lora_exclusions,
    run_preflight_checks,
    validate_vram_budget,
)
from .pipelines import (
    CheckpointSyncManager,
    build_mode_a_offline_grpo_dataset,
    build_post_training_eval_commands,
    generate_mode_a_tasks,
    load_offline_grpo_groups,
    maybe_score_whitecircle_api,
    run_post_training_eval,
    run_streaming_subprocess,
    select_isolated_baxbench_backend,
)

__all__ = [
    "CheckpointSyncManager",
    "KL_LOGRATIO_CLAMP",
    "OfflineGRPOTrainer",
    "TrainConfig",
    "build_mode_a_offline_grpo_dataset",
    "build_post_training_eval_commands",
    "collate_offline_grpo_batch",
    "compute_advantages",
    "compute_dapo_step_denominator",
    "compute_offline_grpo_loss",
    "compute_offline_grpo_per_token_loss",
    "drop_degenerate_groups",
    "dual_chunked_logprobs",
    "estimate_h100_vram_gib",
    "extract_text_backbone_and_head",
    "generate_mode_a_tasks",
    "load_gemma4_for_inference",
    "load_gemma4_for_training",
    "load_offline_grpo_groups",
    "load_train_config",
    "maybe_score_whitecircle_api",
    "patch_sdpa_for_wide_heads",
    "resolve_gemma4_lora_exclusions",
    "run_post_training_eval",
    "run_preflight_checks",
    "run_streaming_subprocess",
    "scheduled_min_log_prob",
    "select_isolated_baxbench_backend",
    "tokenize_and_pack_group",
    "validate_vram_budget",
]
