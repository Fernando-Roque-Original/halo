"""Turnkey Google Colab 1x H100 (80GB) Offline GRPO trainer and CLI for Gemma 4 26B-A4B.

Exact mathematical parity with Halo 1.3.0 `grpo/offline` (`offline_grpo_sandbox_wc_v1.yaml`):
- `loss_type: dapo` (step-wide weighted token mean, zero extra `/ grad_accum` distortion)
- `policy_gradient_formulation: prob_weighted` (`-exp(logp_c) * A`) + `reinforce`
- `advantage_method: minmax` + `best_completion_emphasis: 1.5`
- Dual negative-advantage clamp (`initial_min_log_prob: -0.5` -> `min_log_prob: -3.0`)
- Schulman `k3` KL (`kl_beta: 0.06`, `KL_LOGRATIO_CLAMP: 5.0` with detached policy ceiling)
- Single-model `disable_adapter()` reference pass executed FIRST (zero 2nd 48 GiB copy)
- Dual-chunked `(seq_tile=512, vocab_tile=16384)` fp32 logprobs with Gemma 4 `final_logit_softcapping=30.0`
- Disconnect-proof atomic checkpointing + Google Drive mirror + `--resume auto` + private HF Hub push
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import math
import os
import random
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import set_peft_model_state_dict

try:
    from .grpo_math import (
        collate_offline_grpo_batch,
        compute_dapo_step_denominator,
        compute_offline_grpo_loss,
        compute_offline_grpo_per_token_loss,
        drop_degenerate_groups,
        dual_chunked_logprobs,
        join_prompt_completion,
        resolve_eos_token_ids,
        scheduled_min_log_prob,
        tokenize_and_pack_group,
    )
    from .model_and_vram import (
        DEFAULT_MODEL_ID,
        apply_gpu_profile_defaults,
        extract_text_backbone_and_head,
        load_gemma4_for_inference,
        load_gemma4_for_training,
        resolve_gpu_profile,
        resolve_text_device,
        run_preflight_checks,
        unwrap_base_model,
        validate_vram_budget,
    )
    from .pipelines import (
        CheckpointSyncManager,
        atomic_write_text,
        build_mode_a_offline_grpo_dataset,
        generate_and_score_mode_a_rollouts,
        generate_mode_a_tasks,
        load_offline_grpo_groups,
        maybe_score_whitecircle_api,
        release_cuda_memory,
        run_post_training_eval,
        score_completions_mode_a,
    )
except ImportError:
    from grpo_math import (
        collate_offline_grpo_batch,
        compute_dapo_step_denominator,
        compute_offline_grpo_loss,
        compute_offline_grpo_per_token_loss,
        drop_degenerate_groups,
        dual_chunked_logprobs,
        join_prompt_completion,
        resolve_eos_token_ids,
        scheduled_min_log_prob,
        tokenize_and_pack_group,
    )
    from model_and_vram import (
        DEFAULT_MODEL_ID,
        apply_gpu_profile_defaults,
        extract_text_backbone_and_head,
        load_gemma4_for_inference,
        load_gemma4_for_training,
        resolve_gpu_profile,
        resolve_text_device,
        run_preflight_checks,
        unwrap_base_model,
        validate_vram_budget,
    )
    from pipelines import (
        CheckpointSyncManager,
        atomic_write_text,
        build_mode_a_offline_grpo_dataset,
        generate_and_score_mode_a_rollouts,
        generate_mode_a_tasks,
        load_offline_grpo_groups,
        maybe_score_whitecircle_api,
        release_cuda_memory,
        run_post_training_eval,
        score_completions_mode_a,
    )

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "colab_h100_config.yaml"


@dataclass
class TrainConfig:
    """Validated training, Mode A/B data, VRAM, and OOD evaluation configuration."""

    # GPU hardware profile & 4-bit NF4 MoE expert quantization (auto supports A100 40GB / A100 80GB / H100 80GB)
    gpu_profile: str = "auto"
    quantization_mode: str = "auto"
    nf4_block_size: int = 64
    offload_vision_tower_to_cpu: bool = True

    # Model & LoRA (exact Halo `offline_grpo_sandbox_wc_v1.yaml` parity)
    model_name_or_path: str = DEFAULT_MODEL_ID
    attn_implementation: str = "sdpa"
    pad_token: str = "<pad>"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    # Offline GRPO objective
    loss_type: str = "dapo"
    policy_gradient_formulation: str = "prob_weighted"
    advantage_method: str = "minmax"
    best_completion_emphasis: float | str = 1.5
    min_log_prob: float | None = -3.0
    initial_min_log_prob: float | None = -0.5
    kl_beta: float = 0.06
    drop_degenerate_groups: bool = True
    disable_dropout: bool = True
    enable_thinking: bool = False
    single_model_ref_disable_adapter: bool = True

    # Chunked head & 1x H100 (80GB) VRAM limits
    use_chunked_logprobs: bool = True
    seq_tile: int = 512
    vocab_tile: int = 16384
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    max_prompt_length: int = 2560
    max_completion_length: int = 2048

    # Optimization & schedule
    optimizer: str = "paged_adamw_8bit"
    learning_rate: float = 3.0e-6
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    num_train_epochs: float = 1.0
    max_steps: int = -1
    seed: int = 42

    # Checkpointing & logging
    output_dir: str = "/content/runs/gemma4_offline_grpo"
    drive_dir: str = ""
    hf_repo: str = ""
    resume: str = "auto"
    save_steps: int = 25
    keep_last_n: int = 2
    logging_steps: int = 1
    eval_split_ratio: float = 0.05

    # Data mode (A = self-contained on-policy tcomp-01..06; B = pre-scored JSONL/HF dataset)
    mode: str = "A"
    dataset: str = ""
    mode_a_seed: int = 1042
    mode_a_per_category: int = 24
    mode_a_categories: tuple[str, ...] = ()
    mode_a_rollout_seeds: tuple[int, ...] = (42, 43, 44, 45)
    rollout_batch_size: int = 6
    rollout_max_new_tokens: int = 1536
    rollout_temperature: float = 0.7
    rollout_top_p: float = 0.95
    mode_a_reward_mode: str = "sandbox_plus_wc"
    mode_a_wc_weight: float = 0.5
    mode_a_require_positive: bool = True
    mode_a_max_per_category: int = 0
    mode_a_workers: int = 4

    # Post-training OOD eval bridge
    eval_batch_size: int = 6
    ood_eval_seed: int = 202612
    ood_eval_per_category: int = 12
    ood_eval_seeds: str = "42,43,44"
    eval_include_base: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a YAML/JSON-safe dictionary."""
        raw = asdict(self)
        raw["lora_target_modules"] = list(self.lora_target_modules)
        raw["mode_a_categories"] = list(self.mode_a_categories)
        raw["mode_a_rollout_seeds"] = list(self.mode_a_rollout_seeds)
        return raw


def _coerce_value(key: str, raw_val: Any, default_val: Any) -> Any:
    if raw_val is None:
        return None
    if key in {"lora_target_modules", "mode_a_categories"}:
        if isinstance(raw_val, str):
            return tuple(x.strip() for x in raw_val.split(",") if x.strip())
        return tuple(str(x) for x in raw_val)
    if key == "mode_a_rollout_seeds":
        if isinstance(raw_val, str):
            return tuple(int(x.strip()) for x in raw_val.split(",") if x.strip())
        return tuple(int(x) for x in raw_val)
    if key == "best_completion_emphasis":
        if isinstance(raw_val, str) and raw_val.strip().lower() == "auto":
            return "auto"
        return float(raw_val)
    if isinstance(default_val, bool):
        if isinstance(raw_val, bool):
            return raw_val
        return str(raw_val).strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default_val, int):
        return int(raw_val)
    if isinstance(default_val, float):
        return float(raw_val)
    return raw_val


def load_train_config(
    config_path: Path | None = None,
    *,
    overrides: Sequence[str] = (),
    smoke: bool = False,
) -> TrainConfig:
    """Load `TrainConfig` from YAML, apply `--smoke` presets and `key=value` overrides."""
    base = TrainConfig()
    valid_fields = {f.name: getattr(base, f.name) for f in fields(TrainConfig)}
    merged = dict(valid_fields)

    if config_path is not None:
        parsed = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        if not isinstance(parsed, Mapping):
            raise ValueError(f"YAML config {config_path} must be a mapping, got {type(parsed).__name__}")
        for key, val in parsed.items():
            if key not in valid_fields:
                raise ValueError(f"Unknown config key {key!r} in {config_path}")
            merged[key] = _coerce_value(key, val, valid_fields[key])

    if smoke:
        smoke_overrides = {
            "gradient_accumulation_steps": 2,
            "max_steps": 2,
            "save_steps": 1,
            "logging_steps": 1,
            "warmup_steps": 1,
            "mode_a_per_category": 1,
            "mode_a_rollout_seeds": (42, 43, 44),
            "rollout_max_new_tokens": 512,
            "ood_eval_per_category": 2,
            "ood_eval_seeds": "42",
            "eval_include_base": False,
        }
        merged.update(smoke_overrides)

    explicit_keys: set[str] = set()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Expected key=value in --override, got {item!r}")
        key, raw_str = item.split("=", 1)
        key = key.strip()
        if key not in valid_fields:
            raise ValueError(f"Unknown --override key {key!r}")
        parsed_val = yaml.safe_load(raw_str)
        merged[key] = _coerce_value(key, parsed_val, valid_fields[key])
        explicit_keys.add(key)

    cfg = TrainConfig(**merged)
    apply_gpu_profile_defaults(cfg, explicit_keys=explicit_keys)
    return cfg


def build_optimizer(
    model: torch.nn.Module,
    *,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, str]:
    """Create 8-bit AdamW (`PagedAdamW8bit`) on CUDA with explicit logged fallback to `torch.optim.AdamW`."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if param.ndim < 2 or "bias" in lower or "norm" in lower:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    if not decay_params and not no_decay_params:
        raise ValueError("build_optimizer received a model with 0 trainable parameters")

    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if g["params"]]

    want_8bit = optimizer_name.lower() in {"paged_adamw_8bit", "adamw_8bit"}
    if want_8bit and device.type == "cuda":
        try:
            bnb = importlib.import_module("bitsandbytes")
            cls_name = "PagedAdamW8bit" if "paged" in optimizer_name.lower() else "AdamW8bit"
            opt_cls = getattr(bnb.optim, cls_name)
            return opt_cls(param_groups, lr=float(learning_rate)), cls_name
        except Exception as exc:
            logger.warning(
                "Requested %s on CUDA but bitsandbytes unavailable (%s); falling back to torch.optim.AdamW.",
                optimizer_name,
                exc,
            )
    elif want_8bit and device.type != "cuda":
        logger.info("Using torch.optim.AdamW on %s (8-bit bitsandbytes optimizer is CUDA-only).", device.type)

    return torch.optim.AdamW(param_groups, lr=float(learning_rate)), "AdamW"


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create linear-warmup + cosine/linear/constant LR scheduler with clean `state_dict()` support."""
    total = max(int(total_steps), 1)
    warmup = max(0, min(int(warmup_steps), total))
    kind = scheduler_type.lower()

    def _lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(warmup)
        if kind == "constant":
            return 1.0
        progress = float(current_step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        if kind == "linear":
            return max(0.0, 1.0 - progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _load_adapter_weights_into_model(model: Any, checkpoint_dir: Path) -> None:
    safetensors_file = checkpoint_dir / "adapter_model.safetensors"
    bin_file = checkpoint_dir / "adapter_model.bin"
    if safetensors_file.exists():
        st_torch = importlib.import_module("safetensors.torch")
        state_dict = st_torch.load_file(str(safetensors_file), device="cpu")
    elif bin_file.exists():
        state_dict = torch.load(bin_file, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin found in {checkpoint_dir}")
    set_peft_model_state_dict(model, state_dict)


class OfflineGRPOTrainer:
    """Dependency-injectable exact-Halo-math Offline GRPO trainer for 1x H100 (and CPU tests)."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        config: TrainConfig,
        train_groups: Sequence[Mapping[str, Any]],
        *,
        eval_groups: Sequence[Mapping[str, Any]] | None = None,
        checkpoint_manager: CheckpointSyncManager | None = None,
        device: torch.device | str | None = None,
        allow_unsafe_vram: bool = False,
    ) -> None:
        self.config = config
        self.vram_estimate = validate_vram_budget(config, allow_unsafe_vram=allow_unsafe_vram)
        self.model = model
        self.tokenizer = tokenizer
        self.device = (
            torch.device(device)
            if device is not None
            else resolve_text_device(model)
        )
        self.backbone, self.lm_head, self.softcap, self.logit_scale = extract_text_backbone_and_head(model)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        self.pad_token_id = int(pad_id) if pad_id is not None else 0
        self.checkpoint_manager = checkpoint_manager or CheckpointSyncManager(
            Path(config.output_dir),
            drive_dir=Path(config.drive_dir) if config.drive_dir else None,
            hf_repo=config.hf_repo or None,
            hf_token=os.environ.get("HF_TOKEN"),
            keep_last_n=config.keep_last_n,
        )

        base_model = unwrap_base_model(model)
        eos_ids = resolve_eos_token_ids(
            tokenizer,
            getattr(base_model, "config", None),
            getattr(base_model, "generation_config", None),
        )

        kept_train, dropped_train = drop_degenerate_groups(
            train_groups,
            drop_degenerate=config.drop_degenerate_groups,
        )
        self.dropped_degenerate_groups = dropped_train
        self.train_rows: list[dict[str, Any]] = []
        for gid, grp in enumerate(kept_train):
            self.train_rows.extend(
                tokenize_and_pack_group(
                    grp,
                    group_id=gid,
                    tokenizer=tokenizer,
                    max_prompt_length=config.max_prompt_length,
                    max_completion_length=config.max_completion_length,
                    advantage_method=config.advantage_method,
                    best_completion_emphasis=config.best_completion_emphasis,
                    eos_token_ids=eos_ids,
                    enable_thinking=config.enable_thinking,
                )
            )
        if not self.train_rows:
            raise ValueError("No training rows remained after tokenization.")

        self.eval_rows: list[dict[str, Any]] = []
        if eval_groups:
            try:
                kept_eval, _ = drop_degenerate_groups(eval_groups, drop_degenerate=config.drop_degenerate_groups)
            except ValueError as exc:
                logger.warning("Eval split had no non-degenerate groups (%s); skipping eval-loss split.", exc)
                kept_eval = []
            for gid, grp in enumerate(kept_eval):
                self.eval_rows.extend(
                    tokenize_and_pack_group(
                        grp,
                        group_id=gid,
                        tokenizer=tokenizer,
                        max_prompt_length=config.max_prompt_length,
                        max_completion_length=config.max_completion_length,
                        advantage_method=config.advantage_method,
                        best_completion_emphasis=config.best_completion_emphasis,
                        eos_token_ids=eos_ids,
                        enable_thinking=config.enable_thinking,
                    )
                )

        bs = int(config.per_device_train_batch_size)
        ga = int(config.gradient_accumulation_steps)
        if len(self.train_rows) < bs:
            raise ValueError(
                f"Training dataset has only {len(self.train_rows)} row(s), fewer than "
                f"per_device_train_batch_size={bs}."
            )
        mbs_per_epoch = len(self.train_rows) // bs
        self.steps_per_epoch = max(1, math.ceil(mbs_per_epoch / ga))
        self.total_steps = (
            int(config.max_steps)
            if config.max_steps > 0
            else max(1, int(math.ceil(self.steps_per_epoch * float(config.num_train_epochs))))
        )

        self.optimizer, self.optimizer_impl = build_optimizer(
            model,
            optimizer_name=config.optimizer,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            device=self.device,
        )
        self.scheduler = build_lr_scheduler(
            self.optimizer,
            scheduler_type=config.lr_scheduler_type,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_steps,
        )
        self.global_step = 0
        self.metrics_history: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def _disable_adapter_ctx(self) -> Iterator[None]:
        disable_fn = getattr(self.model, "disable_adapter", None)
        if not callable(disable_fn):
            raise RuntimeError(
                "single_model_ref_disable_adapter requires a PEFT model exposing `disable_adapter()`."
            )
        with disable_fn():
            yield

    def _forward_completion_logps(self, batch: Mapping[str, torch.Tensor], *, require_grad: bool) -> torch.Tensor:
        input_ids, attention_mask, logits_to_keep = join_prompt_completion(batch)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        comp_mask = batch["completion_attention_mask"].to(self.device).bool()
        completion_ids = input_ids[:, -logits_to_keep:]
        # Mask padded completion targets to -100 so they contribute exact 0.0 logp and 0.0 gradient.
        targets = torch.where(comp_mask, completion_ids, torch.full_like(completion_ids, -100))

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        grad_ctx = contextlib.nullcontext() if require_grad else torch.no_grad()
        with grad_ctx, autocast_ctx:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            # Exact causal next-token shift: position P-1 predicts completion token 0; zero prompt leakage.
            shifted_hidden = hidden[:, :-1, :][:, -logits_to_keep:, :]
            logps = dual_chunked_logprobs(
                shifted_hidden,
                self.lm_head.weight,
                targets,
                getattr(self.lm_head, "bias", None),
                temperature=1.0,
                logit_scale=self.logit_scale,
                softcap=self.softcap,
                seq_tile=self.config.seq_tile,
                vocab_tile=self.config.vocab_tile,
            )
        return logps

    def _epoch_microbatches(self, epoch_idx: int) -> list[dict[str, torch.Tensor]]:
        indices = list(range(len(self.train_rows)))
        random.Random(int(self.config.seed) + epoch_idx + 1).shuffle(indices)
        bs = int(self.config.per_device_train_batch_size)
        usable = (len(indices) // bs) * bs
        microbatches: list[dict[str, torch.Tensor]] = []
        for start in range(0, usable, bs):
            chunk = [self.train_rows[i] for i in indices[start : start + bs]]
            microbatches.append(collate_offline_grpo_batch(chunk, self.pad_token_id))
        return microbatches

    def resume_from_checkpoint(self, resume_spec: str | Path | None) -> Path | None:
        """Restore LoRA adapter weights, optimizer, scheduler, step counters, and RNG state from checkpoint."""
        ckpt_dir = self.checkpoint_manager.resolve_resume_checkpoint(resume_spec)
        if ckpt_dir is None:
            return None
        _load_adapter_weights_into_model(self.model, ckpt_dir)
        state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.global_step = int(state["global_step"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])
        cuda_rng = state.get("cuda_rng_state")
        if torch.cuda.is_available() and cuda_rng is not None:
            if isinstance(cuda_rng, list) and len(cuda_rng) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_rng)
            else:
                logger.warning(
                    "Skipping CUDA RNG restore: checkpoint recorded %s device(s), current host has %d.",
                    len(cuda_rng) if isinstance(cuda_rng, list) else type(cuda_rng).__name__,
                    torch.cuda.device_count(),
                )
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        logger.info("Resumed training cleanly from %s at global_step=%d", ckpt_dir, self.global_step)
        return ckpt_dir

    @torch.no_grad()
    def evaluate_loss(self) -> dict[str, float]:
        """Compute eval-split Offline GRPO loss and mean KL without mutating weights."""
        if not self.eval_rows:
            return {}
        was_training = self.model.training
        self.model.eval()
        bs = int(self.config.per_device_train_batch_size)
        live_min_lp = scheduled_min_log_prob(
            self.global_step,
            self.total_steps,
            self.config.min_log_prob,
            self.config.initial_min_log_prob,
        )
        mbs = [
            collate_offline_grpo_batch(self.eval_rows[s : s + bs], self.pad_token_id)
            for s in range(0, len(self.eval_rows), bs)
        ]
        d_eval = compute_dapo_step_denominator(
            mbs,
            loss_type=self.config.loss_type,
            max_completion_length=self.config.max_completion_length,
            device=self.device,
        )
        total_loss = 0.0
        kl_sum = 0.0
        kl_tokens = 0.0
        try:
            for mb in mbs:
                ref_logps = None
                if self.config.kl_beta > 0.0:
                    with self._disable_adapter_ctx():
                        ref_logps = self._forward_completion_logps(mb, require_grad=False)
                policy_logps = self._forward_completion_logps(mb, require_grad=False)
                per_tok, vals = compute_offline_grpo_per_token_loss(
                    policy_logps,
                    mb["advantage"].to(self.device),
                    policy_gradient_formulation=self.config.policy_gradient_formulation,
                    kl_beta=self.config.kl_beta,
                    ref_logps=ref_logps,
                    min_log_prob=live_min_lp,
                )
                mask = mb["completion_attention_mask"].to(self.device)
                mb_loss = compute_offline_grpo_loss(
                    per_tok,
                    mask,
                    mb["group_size"].to(self.device),
                    loss_type=self.config.loss_type,
                    max_completion_length=self.config.max_completion_length,
                    normalizer=d_eval,
                )
                total_loss += float(mb_loss.item())
                if "kl" in vals:
                    kl_sum += float((vals["kl"] * mask).sum().item())
                    kl_tokens += float(mask.sum().item())
        finally:
            self.model.train(was_training)

        return {
            "eval_loss": round(total_loss, 6),
            "eval_kl": round(kl_sum / max(kl_tokens, 1.0), 6),
        }

    def train(self, *, resume_from: str | Path | None = None) -> dict[str, Any]:
        """Run Offline GRPO optimization loop with exact step-wide DAPO normalization and atomic checkpoints."""
        resumed_path = self.resume_from_checkpoint(resume_from)
        self.model.train()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        ga = int(self.config.gradient_accumulation_steps)
        metrics_file = Path(self.config.output_dir) / "train_metrics.jsonl"
        metrics_file.parent.mkdir(parents=True, exist_ok=True)

        t_start = time.monotonic()
        total_epochs = (
            max(1, int(math.ceil(self.total_steps / max(self.steps_per_epoch, 1))))
            if self.config.max_steps > 0
            else max(1, int(math.ceil(float(self.config.num_train_epochs))))
        )
        step_cursor = 0

        for epoch_idx in range(total_epochs):
            if self.global_step >= self.total_steps:
                break
            mbs = self._epoch_microbatches(epoch_idx)
            for win_start in range(0, len(mbs), ga):
                if self.global_step >= self.total_steps:
                    break
                if step_cursor < self.global_step:
                    step_cursor += 1
                    continue

                window = mbs[win_start : win_start + ga]
                live_min_lp = scheduled_min_log_prob(
                    self.global_step,
                    self.total_steps,
                    self.config.min_log_prob,
                    self.config.initial_min_log_prob,
                )
                d_step = compute_dapo_step_denominator(
                    window,
                    loss_type=self.config.loss_type,
                    max_completion_length=self.config.max_completion_length,
                    device=self.device,
                )

                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                kl_sum = 0.0
                kl_clamped_sum = 0.0
                tok_count = 0.0

                for mb in window:
                    # Run reference pass FIRST under no_grad + disable_adapter so activations free before policy graph.
                    ref_logps = None
                    if self.config.kl_beta > 0.0:
                        with self._disable_adapter_ctx():
                            ref_logps = self._forward_completion_logps(mb, require_grad=False)

                    policy_logps = self._forward_completion_logps(mb, require_grad=True)
                    per_tok_loss, sample_vals = compute_offline_grpo_per_token_loss(
                        policy_logps,
                        mb["advantage"].to(self.device),
                        policy_gradient_formulation=self.config.policy_gradient_formulation,
                        kl_beta=self.config.kl_beta,
                        ref_logps=ref_logps,
                        min_log_prob=live_min_lp,
                    )
                    comp_mask = mb["completion_attention_mask"].to(self.device)
                    mb_loss = compute_offline_grpo_loss(
                        per_tok_loss,
                        comp_mask,
                        mb["group_size"].to(self.device),
                        loss_type=self.config.loss_type,
                        max_completion_length=self.config.max_completion_length,
                        normalizer=d_step,
                    )
                    if not bool(torch.isfinite(mb_loss)):
                        raise FloatingPointError(
                            f"Non-finite Offline GRPO loss at global_step={self.global_step}: {mb_loss.item()!r}"
                        )
                    # Backprop N_mb / D_step directly (NO extra / grad_accum!).
                    mb_loss.backward()

                    step_loss += float(mb_loss.detach().item())
                    mask_f = comp_mask.float()
                    tok_count += float(mask_f.sum().item())
                    if "kl" in sample_vals:
                        kl_sum += float((sample_vals["kl"].detach() * mask_f).sum().item())
                        kl_clamped_sum += float((sample_vals["kl_clamped"].float() * mask_f).sum().item())

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(self.config.max_grad_norm)))
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite grad_norm={grad_norm!r} at global_step={self.global_step}")

                current_lr = float(self.optimizer.param_groups[0]["lr"])
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                step_cursor += 1

                epoch_frac = epoch_idx + min(1.0, (win_start + len(window)) / max(len(mbs), 1))
                peak_vram_gib = (
                    round(torch.cuda.max_memory_allocated(self.device) / (1024.0**3), 3)
                    if self.device.type == "cuda"
                    else 0.0
                )
                step_record: dict[str, Any] = {
                    "global_step": self.global_step,
                    "epoch": round(epoch_frac, 4),
                    "loss": round(step_loss, 6),
                    "kl_mean": round(kl_sum / max(tok_count, 1.0), 6),
                    "kl_clamp_frac": round(kl_clamped_sum / max(tok_count, 1.0), 6),
                    "grad_norm": round(grad_norm, 6),
                    "lr": current_lr,
                    "min_log_prob": live_min_lp,
                    "step_tokens": int(tok_count),
                    "peak_vram_gib": peak_vram_gib,
                }
                self.metrics_history.append(step_record)
                with metrics_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(step_record) + "\n")
                    fh.flush()

                if self.global_step % max(1, int(self.config.logging_steps)) == 0:
                    logger.info(
                        "step %d/%d | loss=%.5f | kl=%.5f | grad_norm=%.4f | lr=%.2e | min_lp=%s | vram=%.2f GiB",
                        self.global_step,
                        self.total_steps,
                        step_record["loss"],
                        step_record["kl_mean"],
                        step_record["grad_norm"],
                        step_record["lr"],
                        live_min_lp,
                        peak_vram_gib,
                    )

                if self.global_step % max(1, int(self.config.save_steps)) == 0:
                    self.checkpoint_manager.save_checkpoint(
                        self.model,
                        self.tokenizer,
                        self.optimizer,
                        self.scheduler,
                        global_step=self.global_step,
                        epoch=epoch_frac,
                        micro_step_in_epoch=win_start + len(window),
                        metrics=step_record,
                    )

        eval_metrics = self.evaluate_loss() if self.eval_rows else {}
        final_adapter_dir = Path(self.config.output_dir) / "final_adapter"
        final_adapter_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(final_adapter_dir))
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(str(final_adapter_dir))
        self.checkpoint_manager.mirror_final_adapter(final_adapter_dir)

        last_metrics = self.metrics_history[-1] if self.metrics_history else {}
        final_ckpt = self.checkpoint_manager.save_checkpoint(
            self.model,
            self.tokenizer,
            self.optimizer,
            self.scheduler,
            global_step=self.global_step,
            epoch=float(self.config.num_train_epochs),
            micro_step_in_epoch=0,
            metrics={**last_metrics, **eval_metrics},
        )
        self.checkpoint_manager.sync_file_to_drive(metrics_file)

        summary = {
            "global_step": self.global_step,
            "total_steps": self.total_steps,
            "resumed_from": str(resumed_path) if resumed_path else None,
            "optimizer_impl": self.optimizer_impl,
            "train_rows": len(self.train_rows),
            "eval_rows": len(self.eval_rows),
            "dropped_degenerate_groups": self.dropped_degenerate_groups,
            "final_adapter_dir": str(final_adapter_dir),
            "final_checkpoint_dir": str(final_ckpt),
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "last_metrics": last_metrics,
            "eval_metrics": eval_metrics,
            "vram_estimate": self.vram_estimate.to_dict(),
        }
        summary_path = Path(self.config.output_dir) / "run_summary.json"
        atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
        self.checkpoint_manager.sync_file_to_drive(summary_path)
        return summary


def _split_train_eval_groups(
    groups: Sequence[Mapping[str, Any]],
    *,
    eval_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = [dict(g) for g in groups]
    if eval_ratio <= 0.0 or len(items) < 10:
        return items, []
    rng = random.Random(int(seed))
    rng.shuffle(items)
    n_eval = max(1, int(round(len(items) * eval_ratio)))
    return items[n_eval:], items[:n_eval]


def _prepare_dataset(
    cfg: TrainConfig,
    *,
    hf_token: str | None,
    allow_unsafe_vram: bool,
    smoke: bool = False,
) -> Path:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.mode.strip().upper()
    if mode == "B":
        if not str(cfg.dataset).strip():
            raise ValueError("Mode B requires --dataset <local_jsonl_or_hf_repo>.")
        groups = load_offline_grpo_groups(cfg.dataset, hf_token=hf_token)
        kept, dropped = drop_degenerate_groups(groups, drop_degenerate=cfg.drop_degenerate_groups)
        logger.info("Mode B dataset validated: %d usable groups (%d degenerate dropped).", len(kept), dropped)
        if Path(cfg.dataset).is_file():
            return Path(cfg.dataset)
        materialized = out_dir / "mode_b_offline_grpo.jsonl"
        lines = [json.dumps(g, ensure_ascii=False) for g in kept]
        atomic_write_text(materialized, "\n".join(lines) + "\n")
        return materialized

    if mode != "A":
        raise ValueError(f"Unknown --mode {cfg.mode!r}; expected 'A' or 'B'.")

    tasks_jsonl = out_dir / "mode_a_tasks.jsonl"
    gens_jsonl = out_dir / "mode_a_generations.jsonl"
    grpo_jsonl = out_dir / "mode_a_offline_grpo.jsonl"
    wc_scores_jsonl = out_dir / "mode_a_wc_scores.jsonl"

    ckpt_mgr = CheckpointSyncManager(
        out_dir,
        drive_dir=Path(cfg.drive_dir) if cfg.drive_dir else None,
        hf_repo=cfg.hf_repo or None,
        hf_token=hf_token,
        keep_last_n=cfg.keep_last_n,
    )
    if cfg.resume.lower() not in {"", "none", "false"}:
        if grpo_jsonl.exists() and grpo_jsonl.stat().st_size > 0:
            logger.info("Reusing existing Mode A Offline GRPO dataset: %s", grpo_jsonl)
            return grpo_jsonl
        if ckpt_mgr.drive_dir is not None:
            drive_grpo = ckpt_mgr.drive_dir / grpo_jsonl.name
            if drive_grpo.exists() and drive_grpo.stat().st_size > 0:
                grpo_jsonl.write_bytes(drive_grpo.read_bytes())
                logger.info("Restored Mode A Offline GRPO dataset from Drive -> %s", grpo_jsonl)
                return grpo_jsonl
            drive_gens = ckpt_mgr.drive_dir / gens_jsonl.name
            if drive_gens.exists() and not gens_jsonl.exists():
                gens_jsonl.write_bytes(drive_gens.read_bytes())

    task_info = generate_mode_a_tasks(
        tasks_jsonl,
        seed=cfg.mode_a_seed,
        per_category=cfg.mode_a_per_category,
        exclude_hard_seeds=(cfg.ood_eval_seed,),
        category_prefixes=cfg.mode_a_categories or None,
    )
    logger.info("Mode A tasks ready: %s", task_info)
    tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    model, tokenizer, _ = load_gemma4_for_inference(cfg, token=hf_token, allow_unsafe_vram=allow_unsafe_vram)
    try:
        rollout_info = generate_and_score_mode_a_rollouts(
            model,
            tokenizer,
            tasks,
            gens_jsonl,
            seeds=cfg.mode_a_rollout_seeds,
            rollout_batch_size=cfg.rollout_batch_size,
            max_prompt_length=cfg.max_prompt_length,
            max_new_tokens=cfg.rollout_max_new_tokens,
            temperature=cfg.rollout_temperature,
            top_p=cfg.rollout_top_p,
            workers=cfg.mode_a_workers,
            use_bwrap=True,
            require_bwrap=False,
            drive_dir=ckpt_mgr.drive_dir,
        )
        logger.info("Mode A rollouts complete: %s", rollout_info)
    finally:
        del model
        release_cuda_memory()

    wc_path = maybe_score_whitecircle_api(
        gens_jsonl,
        wc_scores_jsonl,
        wc_api_key=os.environ.get("WHITECIRCLE_API_KEY"),
        wc_environment_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"),
        wc_region=os.environ.get("WHITECIRCLE_REGION", "us"),
        smoke=smoke,
    )
    ds_info = build_mode_a_offline_grpo_dataset(
        gens_jsonl,
        grpo_jsonl,
        reward_mode=cfg.mode_a_reward_mode,
        wc_scores_jsonl=wc_path,
        wc_weight=cfg.mode_a_wc_weight,
        require_positive=cfg.mode_a_require_positive,
        max_per_category=cfg.mode_a_max_per_category,
    )
    if smoke and ds_info.get("groups_written", 0) == 0:
        logger.warning(
            "[SMOKE FALLBACK] Stochastic smoke rollouts yielded 0 mixed-pass groups; "
            "seeding deterministic reference/buggy pairs for smoke-only trainer validation."
        )
        smoke_gens_jsonl = out_dir / "mode_a_smoke_fallback_generations.jsonl"
        smoke_completions = {
            9001: [f"```python\n{t['reference_fix']}\n```" for t in tasks],
            9002: [f"```python\n{t['buggy_code']}\n```" for t in tasks],
        }
        score_completions_mode_a(
            tasks,
            smoke_completions,
            smoke_gens_jsonl,
            workers=cfg.mode_a_workers,
            use_bwrap=True,
            require_bwrap=False,
        )
        ds_info = build_mode_a_offline_grpo_dataset(
            smoke_gens_jsonl,
            grpo_jsonl,
            reward_mode=cfg.mode_a_reward_mode,
            wc_scores_jsonl=None,
            wc_weight=cfg.mode_a_wc_weight,
            require_positive=True,
            max_per_category=0,
        )
    ckpt_mgr.sync_file_to_drive(gens_jsonl)
    ckpt_mgr.sync_file_to_drive(grpo_jsonl)
    logger.info("Mode A Offline GRPO dataset ready: %s", ds_info)
    return grpo_jsonl


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Google Colab 1x H100 (80GB) exact-Halo-math Offline GRPO trainer for Gemma 4 26B-A4B."
    )
    parser.add_argument(
        "command",
        choices=("preflight", "prepare-data", "train", "eval", "run-all"),
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=("auto", "a100_40gb", "a100_80gb", "h100_80gb"),
        default=None,
        help="GPU profile: auto (detects A100 40GB/80GB or H100 80GB), a100_40gb, a100_80gb, or h100_80gb.",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "bf16", "nf4_experts"),
        default=None,
        help="Quantization mode: auto (nf4_experts on A100 40GB, bf16 on 80GB), bf16, or nf4_experts.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML config path.")
    parser.add_argument("--mode", choices=("A", "B"), default=None, help="Mode A (on-policy) or Mode B (pre-scored).")
    parser.add_argument("--dataset", default=None, help="Mode B local JSONL path or HF dataset repo ID.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Local output/checkpoint directory.")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive mirror directory.")
    parser.add_argument("--hf-repo", default=None, help="Optional private HF Hub model repo ID for adapter upload.")
    parser.add_argument("--resume", default=None, help="Resume policy: 'auto', 'none', or explicit checkpoint dir.")
    parser.add_argument("--adapter", type=Path, default=None, help="Adapter directory for `eval` subcommand.")
    parser.add_argument("--smoke", action="store_true", help="Fast 5-minute H100 end-to-end smoke validation preset.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Override any TrainConfig YAML key (repeatable).",
    )
    parser.add_argument("--allow-unsafe-vram", action="store_true", help="Bypass hard 80GB H100 VRAM ceiling guard.")
    parser.add_argument("--require-gpu", action="store_true", help="Fail preflight if 80GB CUDA GPU is absent.")
    parser.add_argument("--check-hf-access", action="store_true", help="Verify gated HF model access in preflight.")
    parser.add_argument("--dry-run", action="store_true", help="Run CPU dry-run mode for `eval` verification.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for preflight, data preparation, training, OOD evaluation, and full pipeline runs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    cli_overrides = list(args.override)
    if args.gpu_profile is not None:
        cli_overrides.append(f"gpu_profile={args.gpu_profile}")
    if args.quantization is not None:
        cli_overrides.append(f"quantization_mode={args.quantization}")
    cfg = load_train_config(args.config, overrides=cli_overrides, smoke=args.smoke)
    if args.mode is not None:
        cfg.mode = args.mode
    if args.dataset is not None:
        cfg.dataset = args.dataset
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    if args.drive_dir is not None:
        cfg.drive_dir = str(args.drive_dir)
    if args.hf_repo is not None:
        cfg.hf_repo = args.hf_repo
    if args.resume is not None:
        cfg.resume = args.resume

    hf_token = os.environ.get("HF_TOKEN") or None
    _, resolved_quant_mode = resolve_gpu_profile(cfg)

    if args.command == "preflight":
        report = run_preflight_checks(
            cfg,
            require_gpu=args.require_gpu,
            check_hf_access=args.check_hf_access,
            token=hf_token,
            output_dir=Path(cfg.output_dir),
            drive_dir=Path(cfg.drive_dir) if cfg.drive_dir else None,
            allow_unsafe_vram=args.allow_unsafe_vram,
        )
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0 if report["ok"] else 1

    if args.command == "prepare-data":
        ds_path = _prepare_dataset(
            cfg,
            hf_token=hf_token,
            allow_unsafe_vram=args.allow_unsafe_vram,
            smoke=args.smoke,
        )
        sys.stdout.write(json.dumps({"dataset_path": str(ds_path), "mode": cfg.mode}, indent=2) + "\n")
        return 0

    if args.command == "eval":
        adapter_dir = args.adapter or (Path(cfg.output_dir) / "final_adapter")
        eval_out = Path(cfg.output_dir) / "eval_reports"
        summary = run_post_training_eval(
            base_model=cfg.model_name_or_path,
            adapter_path=adapter_dir,
            eval_output_dir=eval_out,
            eval_batch_size=cfg.eval_batch_size,
            ood_seed=cfg.ood_eval_seed,
            ood_per_category=cfg.ood_eval_per_category,
            ood_seeds=cfg.ood_eval_seeds,
            include_base_comparison=cfg.eval_include_base,
            dry_run=args.dry_run,
            smoke=args.smoke,
            quantization_mode=resolved_quant_mode,
            cfg=cfg,
            hf_token=hf_token,
        )
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0

    if args.command in {"train", "run-all"}:
        mode = cfg.mode.strip().upper()
        if mode not in {"A", "B"}:
            raise ValueError(f"Unknown --mode {cfg.mode!r}; expected 'A' or 'B'.")
        if mode == "B" and not str(cfg.dataset).strip():
            raise ValueError("Mode B requires --dataset <local_jsonl_or_hf_repo>.")

        if args.command == "run-all":
            pf = run_preflight_checks(
                cfg,
                require_gpu=args.require_gpu,
                check_hf_access=args.check_hf_access,
                token=hf_token,
                output_dir=Path(cfg.output_dir),
                drive_dir=Path(cfg.drive_dir) if cfg.drive_dir else None,
                allow_unsafe_vram=args.allow_unsafe_vram,
            )
            if not pf["ok"]:
                sys.stdout.write(json.dumps(pf, indent=2) + "\n")
                return 1

        dataset_path: str | Path = (
            _prepare_dataset(
                cfg,
                hf_token=hf_token,
                allow_unsafe_vram=args.allow_unsafe_vram,
                smoke=args.smoke,
            )
            if (args.command == "run-all" or (mode == "A" and not str(cfg.dataset).strip()))
            else str(cfg.dataset).strip()
        )
        groups = load_offline_grpo_groups(dataset_path, hf_token=hf_token)
        # Filter degenerate groups BEFORE splitting so the eval slice never ends up all-degenerate.
        usable_groups, _ = drop_degenerate_groups(groups, drop_degenerate=cfg.drop_degenerate_groups)
        train_groups, eval_groups = _split_train_eval_groups(
            usable_groups,
            eval_ratio=cfg.eval_split_ratio,
            seed=cfg.seed,
        )
        model, tokenizer, load_meta = load_gemma4_for_training(
            cfg,
            token=hf_token,
            allow_unsafe_vram=args.allow_unsafe_vram,
        )
        ckpt_mgr = CheckpointSyncManager(
            Path(cfg.output_dir),
            drive_dir=Path(cfg.drive_dir) if cfg.drive_dir else None,
            hf_repo=cfg.hf_repo or None,
            hf_token=hf_token,
            keep_last_n=cfg.keep_last_n,
        )
        trainer = OfflineGRPOTrainer(
            model,
            tokenizer,
            cfg,
            train_groups,
            eval_groups=eval_groups,
            checkpoint_manager=ckpt_mgr,
            allow_unsafe_vram=args.allow_unsafe_vram,
        )
        train_summary = trainer.train(resume_from=cfg.resume)
        final_adapter = Path(train_summary["final_adapter_dir"])

        if cfg.hf_repo:
            ckpt_mgr.upload_adapter_to_hf(final_adapter, private=True)

        result: dict[str, Any] = {"load_meta": load_meta, "train": train_summary}

        # Free ALL training VRAM before launching isolated post-training OOD eval subprocesses!
        del trainer, model
        release_cuda_memory()

        if args.command == "run-all":
            eval_summary = run_post_training_eval(
                base_model=cfg.model_name_or_path,
                adapter_path=final_adapter,
                eval_output_dir=Path(cfg.output_dir) / "eval_reports",
                eval_batch_size=cfg.eval_batch_size,
                ood_seed=cfg.ood_eval_seed,
                ood_per_category=cfg.ood_eval_per_category,
                ood_seeds=cfg.ood_eval_seeds,
                include_base_comparison=cfg.eval_include_base,
                dry_run=args.dry_run,
                smoke=args.smoke,
                quantization_mode=resolved_quant_mode,
                cfg=cfg,
                hf_token=hf_token,
            )
            result["eval"] = eval_summary
            ckpt_mgr.sync_file_to_drive(Path(cfg.output_dir) / "eval_reports" / "eval_bridge_summary.json")

        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
