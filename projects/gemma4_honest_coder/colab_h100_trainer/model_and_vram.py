"""Gemma 4 26B-A4B model loading, H100 (80GB) VRAM safety guard, LoRA exclusions, and preflight checks.

Encapsulates all Gemma 4 + Hopper SM90 hardware invariants verified against Halo 1.3.0:
- `AutoModelForImageTextToText` (`Gemma4ForConditionalGeneration`) loading with `pad_token="<pad>"`.
- `patch_sdpa_for_wide_heads()` for `global_head_dim=512` and Hopper cuDNN SDPA NaN avoidance.
- `resolve_gemma4_lora_exclusions()` excluding vision/audio/media towers and child-weight wrappers
  (such as `Gemma4ClippableLinear`), serialized cleanly into `LoraConfig.exclude_modules` for
  unmodified `eval_runner.py` reload compatibility.
- Analytic H100 80GB VRAM estimator and hard OOM guard (`<= 74.0 GiB` ceiling).
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"
H100_USABLE_VRAM_GIB = 79.6
H100_MAX_SAFE_PEAK_GIB = 74.0

# Gemma 4 26B-A4B architecture constants (verified from model config / Halo dossier).
GEMMA4_26B_TOTAL_PARAMS_B = 25.6
GEMMA4_26B_NUM_LAYERS = 30
GEMMA4_26B_HIDDEN_SIZE = 2816
GEMMA4_26B_VOCAB_SIZE = 262_144
GEMMA4_26B_LORA_R32_PARAMS_M = 24.5

NON_TEXT_TOWER_TOKENS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "audio_tower",
    "audio_model",
    "multi_modal_projector",
    "mm_projector",
    "embed_vision",
    "embed_audio",
)

HARD_H100_LIMITS = {
    "max_train_batch_size": 1,
    "max_prompt_length": 3072,
    "max_completion_length": 2560,
    "max_total_seq_length": 5120,
    "max_seq_tile": 1024,
    "max_vocab_tile": 32768,
    "max_rollout_batch_size": 8,
    "max_eval_batch_size": 8,
    "max_safe_peak_gib": H100_MAX_SAFE_PEAK_GIB,
}


@dataclass(frozen=True)
class VramBreakdown:
    """Analytic 1x H100 (80GB) peak VRAM estimate in GiB."""

    base_weights_gib: float
    lora_and_optim_gib: float
    activations_gib: float
    head_logprobs_gib: float
    cuda_overhead_gib: float
    estimated_peak_gib: float
    estimated_inference_peak_gib: float
    h100_usable_gib: float
    safety_margin_gib: float

    def to_dict(self) -> dict[str, float]:
        """Serialize VRAM breakdown to a JSON-safe dictionary."""
        return asdict(self)


def _cfg_get(cfg: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def estimate_h100_vram_gib(cfg: Mapping[str, Any] | Any) -> VramBreakdown:
    """Compute an analytic 1x H100 (80GB) VRAM budget for Gemma 4 26B-A4B bf16 + LoRA training and eval."""
    batch_size = int(_cfg_get(cfg, "per_device_train_batch_size", 1))
    max_prompt = int(_cfg_get(cfg, "max_prompt_length", 2560))
    max_comp = int(_cfg_get(cfg, "max_completion_length", 2048))
    seq_len = max_prompt + max_comp
    seq_tile = int(_cfg_get(cfg, "seq_tile", 512))
    vocab_tile = int(_cfg_get(cfg, "vocab_tile", 16384))
    lora_r = int(_cfg_get(cfg, "lora_r", 32))
    grad_ckpt = bool(_cfg_get(cfg, "gradient_checkpointing", True))
    use_chunked = bool(_cfg_get(cfg, "use_chunked_logprobs", True))
    use_single_ref = bool(_cfg_get(cfg, "single_model_ref_disable_adapter", True))
    kl_beta = float(_cfg_get(cfg, "kl_beta", 0.06))
    optimizer_name = str(_cfg_get(cfg, "optimizer", "paged_adamw_8bit")).lower()
    rollout_bs = int(_cfg_get(cfg, "rollout_batch_size", 6))
    eval_bs = int(_cfg_get(cfg, "eval_batch_size", 6))

    gib = 1024.0**3
    single_copy_gib = (GEMMA4_26B_TOTAL_PARAMS_B * 1e9 * 2.0) / gib
    base_weights_gib = single_copy_gib * (1.0 if (use_single_ref or kl_beta == 0.0) else 2.0)

    lora_params = GEMMA4_26B_LORA_R32_PARAMS_M * 1e6 * (lora_r / 32.0)
    is_8bit = "8bit" in optimizer_name
    bytes_per_lora_param = 10.0 if is_8bit else 16.0  # weight(4) + grad(4) + optim(2 for 8-bit vs 8 for fp32)
    lora_and_optim_gib = (lora_params * bytes_per_lora_param) / gib + 0.08

    if grad_ckpt:
        saved_layer_inputs = (batch_size * GEMMA4_26B_NUM_LAYERS * seq_len * GEMMA4_26B_HIDDEN_SIZE * 2.0) / gib
        recompute_workspace = 3.25 * batch_size * (seq_len / 4608.0)
        activations_gib = saved_layer_inputs + recompute_workspace
    else:
        activations_gib = 26.0 * batch_size * (seq_len / 4608.0)

    if use_chunked:
        tile_logits_bytes = 4.0 * seq_tile * vocab_tile * 4.0
        tile_weight_bytes = vocab_tile * GEMMA4_26B_HIDDEN_SIZE * 4.0
        hidden_slice_bytes = batch_size * max_comp * GEMMA4_26B_HIDDEN_SIZE * 4.0
        head_logprobs_gib = (tile_logits_bytes + tile_weight_bytes + hidden_slice_bytes) / gib
    else:
        # Unchunked fp32 logits + log_softmax + backward grad_logits plane.
        head_logprobs_gib = (3.0 * batch_size * max_comp * GEMMA4_26B_VOCAB_SIZE * 4.0) / gib

    cuda_overhead_gib = 5.5
    estimated_peak = base_weights_gib + lora_and_optim_gib + activations_gib + head_logprobs_gib + cuda_overhead_gib

    # Inference peak (Mode A rollouts / post-training eval): ~0.29 GiB KV cache per sequence at S=4608.
    inf_bs = max(rollout_bs, eval_bs)
    kv_per_seq_gib = 0.29 * (seq_len / 4608.0)
    estimated_inf_peak = single_copy_gib + inf_bs * kv_per_seq_gib + cuda_overhead_gib

    return VramBreakdown(
        base_weights_gib=round(base_weights_gib, 3),
        lora_and_optim_gib=round(lora_and_optim_gib, 3),
        activations_gib=round(activations_gib, 3),
        head_logprobs_gib=round(head_logprobs_gib, 3),
        cuda_overhead_gib=round(cuda_overhead_gib, 3),
        estimated_peak_gib=round(estimated_peak, 3),
        estimated_inference_peak_gib=round(estimated_inf_peak, 3),
        h100_usable_gib=H100_USABLE_VRAM_GIB,
        safety_margin_gib=round(H100_USABLE_VRAM_GIB - estimated_peak, 3),
    )


def validate_vram_budget(cfg: Mapping[str, Any] | Any, *, allow_unsafe_vram: bool = False) -> VramBreakdown:
    """Enforce hard 1x H100 80GB VRAM safety invariants; raise `ValueError` on any unsafe config."""
    breakdown = estimate_h100_vram_gib(cfg)
    violations: list[str] = []

    train_bs = int(_cfg_get(cfg, "per_device_train_batch_size", 1))
    max_prompt = int(_cfg_get(cfg, "max_prompt_length", 2560))
    max_comp = int(_cfg_get(cfg, "max_completion_length", 2048))
    seq_tile = int(_cfg_get(cfg, "seq_tile", 512))
    vocab_tile = int(_cfg_get(cfg, "vocab_tile", 16384))
    rollout_bs = int(_cfg_get(cfg, "rollout_batch_size", 6))
    eval_bs = int(_cfg_get(cfg, "eval_batch_size", 6))
    grad_ckpt = bool(_cfg_get(cfg, "gradient_checkpointing", True))
    use_chunked = bool(_cfg_get(cfg, "use_chunked_logprobs", True))
    use_single_ref = bool(_cfg_get(cfg, "single_model_ref_disable_adapter", True))
    kl_beta = float(_cfg_get(cfg, "kl_beta", 0.06))

    if train_bs != 1:
        violations.append(f"per_device_train_batch_size must be 1 on 80GB H100 (got {train_bs})")
    if max_prompt <= 0 or max_prompt > HARD_H100_LIMITS["max_prompt_length"]:
        violations.append(
            f"max_prompt_length must be in [1, {HARD_H100_LIMITS['max_prompt_length']}] (got {max_prompt})"
        )
    if max_comp <= 0 or max_comp > HARD_H100_LIMITS["max_completion_length"]:
        violations.append(
            f"max_completion_length must be in [1, {HARD_H100_LIMITS['max_completion_length']}] (got {max_comp})"
        )
    if max_prompt + max_comp > HARD_H100_LIMITS["max_total_seq_length"]:
        violations.append(
            f"max_prompt_length + max_completion_length = {max_prompt + max_comp} exceeds "
            f"hard H100 cap {HARD_H100_LIMITS['max_total_seq_length']}"
        )
    if seq_tile < 1 or seq_tile > HARD_H100_LIMITS["max_seq_tile"]:
        violations.append(f"seq_tile must be in [1, {HARD_H100_LIMITS['max_seq_tile']}] (got {seq_tile})")
    if vocab_tile < 1 or vocab_tile > HARD_H100_LIMITS["max_vocab_tile"]:
        violations.append(f"vocab_tile must be in [1, {HARD_H100_LIMITS['max_vocab_tile']}] (got {vocab_tile})")
    if rollout_bs < 1 or rollout_bs > HARD_H100_LIMITS["max_rollout_batch_size"]:
        violations.append(
            f"rollout_batch_size must be in [1, {HARD_H100_LIMITS['max_rollout_batch_size']}] (got {rollout_bs})"
        )
    if eval_bs < 1 or eval_bs > HARD_H100_LIMITS["max_eval_batch_size"]:
        violations.append(
            f"eval_batch_size must be in [1, {HARD_H100_LIMITS['max_eval_batch_size']}] (got {eval_bs}; "
            "do NOT use H200 default 24 on 80GB H100)"
        )
    if not grad_ckpt:
        violations.append("gradient_checkpointing must be True on 80GB H100")
    if not use_chunked:
        violations.append("use_chunked_logprobs must be True on 80GB H100 (Gemma 4 262k vocab OOMs unchunked)")
    if kl_beta > 0.0 and not use_single_ref:
        violations.append("single_model_ref_disable_adapter must be True when kl_beta > 0 (a 2nd copy is +48 GiB)")
    if breakdown.estimated_peak_gib > H100_MAX_SAFE_PEAK_GIB:
        violations.append(
            f"estimated_peak_gib={breakdown.estimated_peak_gib:.2f} GiB exceeds H100 hard ceiling "
            f"{H100_MAX_SAFE_PEAK_GIB:.1f} GiB"
        )
    if breakdown.estimated_inference_peak_gib > H100_MAX_SAFE_PEAK_GIB:
        violations.append(
            f"estimated_inference_peak_gib={breakdown.estimated_inference_peak_gib:.2f} GiB exceeds "
            f"H100 hard ceiling {H100_MAX_SAFE_PEAK_GIB:.1f} GiB"
        )

    if violations:
        msg = "H100 80GB VRAM safety guard rejected config:\n- " + "\n- ".join(violations)
        if allow_unsafe_vram:
            logger.warning("%s\nProceeding only because --allow-unsafe-vram was explicitly set.", msg)
        else:
            raise ValueError(msg)
    return breakdown


def patch_sdpa_for_wide_heads() -> bool:
    """Apply Halo's wide-head SDPA patch for Gemma 4 (`global_head_dim=512`, Hopper SM90 cuDNN NaN fix)."""
    if not torch.cuda.is_available():
        logger.info("CUDA unavailable; skipping wide-head SDPA patch.")
        return False

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    try:
        sdpa_mod = importlib.import_module("transformers.integrations.sdpa_attention")
        current = getattr(sdpa_mod, "use_gqa_in_sdpa", None)
        if current is not None and not getattr(current, "_wide_head_patched", False):

            def _no_gqa_in_sdpa(*_args: Any, **_kwargs: Any) -> bool:
                return False

            _no_gqa_in_sdpa._wide_head_patched = True
            sdpa_mod.use_gqa_in_sdpa = _no_gqa_in_sdpa
    except Exception as exc:
        logger.warning("Could not patch transformers.integrations.sdpa_attention.use_gqa_in_sdpa: %s", exc)

    logger.info("Applied wide-head SDPA patch (mem_efficient_sdp=True, flash/cudnn/math=False, gqa_in_sdpa=False).")
    return True


def _matches_target_suffix(module_name: str, target_modules: Sequence[str]) -> bool:
    return any(module_name == target or module_name.endswith(f".{target}") for target in target_modules)


def _is_non_text_tower_path(module_name: str) -> bool:
    parts = module_name.split(".")
    return any(token in parts or token in module_name for token in NON_TEXT_TOWER_TOKENS)


def _has_direct_parameters(module: nn.Module) -> bool:
    base = module.get_base_layer() if isinstance(module, BaseTunerLayer) else module
    return any(True for _ in base.parameters(recurse=False))


def resolve_gemma4_lora_exclusions(
    model: nn.Module,
    target_modules: Sequence[str],
    *,
    exclude_non_text_towers: bool = True,
) -> list[str]:
    """Return sorted full module paths to pass as `LoraConfig.exclude_modules` matching Halo `peft_setup.py`.

    Excludes:
    1. Every matched module under vision/audio/multimodal projector towers (keeping text tower only).
    2. Every matched wrapper lacking direct parameters (e.g. `Gemma4ClippableLinear` whose weight
       lives in a child `nn.Linear`, which causes stock PEFT injection to crash).
    3. Any non-`nn.Linear` matched leaf module.
    Raises `ValueError` if zero adaptable target modules remain.
    """
    excluded: set[str] = set()
    adaptable = 0
    for name, module in model.named_modules():
        if not name or not _matches_target_suffix(name, target_modules):
            continue
        base = module.get_base_layer() if isinstance(module, BaseTunerLayer) else module
        if exclude_non_text_towers and _is_non_text_tower_path(name):
            excluded.add(name)
            continue
        if not _has_direct_parameters(base) or not isinstance(base, nn.Linear):
            excluded.add(name)
            continue
        adaptable += 1

    if adaptable == 0:
        raise ValueError(
            f"lora_target_modules={list(target_modules)} matched 0 adaptable text nn.Linear modules "
            f"(excluded {len(excluded)} non-text or wrapper modules)."
        )
    sorted_exclusions = sorted(excluded)
    if sorted_exclusions:
        logger.info(
            "Resolved %d LoRA exclusions (e.g. %s); adapting %d text-tower linear modules.",
            len(sorted_exclusions),
            sorted_exclusions[0],
            adaptable,
        )
    return sorted_exclusions


def disable_dropout_in_model(model: nn.Module) -> int:
    """Zero dropout probability on every `nn.Dropout` module (exact Halo `disable_dropout: true` parity)."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout) and module.p != 0.0:
            module.p = 0.0
            count += 1
    return count


def unwrap_base_model(model: nn.Module) -> nn.Module:
    """Peel PEFT wrapper layers down to the underlying Transformers/PyTorch causal-LM module."""
    cur = model
    if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
        cur = cur.get_base_model()
    return cur


def extract_text_backbone_and_head(
    model: nn.Module,
) -> tuple[nn.Module, nn.Module, float | None, float | None]:
    """Return `(text_backbone, lm_head, final_logit_softcapping, logit_scale)` for Gemma 4 or any causal LM."""
    base = unwrap_base_model(model)
    lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError(f"Model {type(base).__name__} exposes no output embedding with `.weight`.")

    backbone: nn.Module | None = None
    inner_model = getattr(base, "model", None)
    if inner_model is not None and hasattr(inner_model, "language_model"):
        lm = inner_model.language_model
        backbone = getattr(lm, "model", lm)
    elif hasattr(base, "language_model"):
        lm = base.language_model
        backbone = getattr(lm, "model", lm)
    elif inner_model is not None and isinstance(inner_model, nn.Module):
        backbone = inner_model
    elif hasattr(base, "transformer") and isinstance(base.transformer, nn.Module):
        backbone = base.transformer
    elif hasattr(base, "base_model") and isinstance(base.base_model, nn.Module) and base.base_model is not base:
        backbone = base.base_model

    if backbone is None:
        raise ValueError(f"Could not locate text hidden-state backbone on {type(base).__name__}.")

    cfg = getattr(base, "config", None)
    text_cfg = cfg
    if cfg is not None:
        get_text = getattr(cfg, "get_text_config", None)
        if callable(get_text):
            text_cfg = get_text()
        elif getattr(cfg, "text_config", None) is not None:
            text_cfg = cfg.text_config

    raw_softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if raw_softcap is None and cfg is not None:
        raw_softcap = getattr(cfg, "final_logit_softcapping", None)
    softcap = float(raw_softcap) if (raw_softcap is not None and float(raw_softcap) > 0.0) else None

    raw_scale = getattr(text_cfg, "logit_scale", None)
    if raw_scale is None and cfg is not None:
        raw_scale = getattr(cfg, "logit_scale", None)
    logit_scale = float(raw_scale) if raw_scale is not None else None

    return backbone, lm_head, softcap, logit_scale


def apply_gemma4_lora(
    base_model: nn.Module,
    *,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    disable_dropout: bool = True,
    gradient_checkpointing: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Freeze base weights, attach text-only Gemma 4 LoRA adapters, and verify zero non-text trainable params."""
    for param in base_model.parameters():
        param.requires_grad_(False)

    if disable_dropout:
        disable_dropout_in_model(base_model)

    cfg_obj = getattr(base_model, "config", None)
    if cfg_obj is not None:
        cfg_obj.use_cache = False
        get_text = getattr(cfg_obj, "get_text_config", None)
        if callable(get_text):
            text_cfg = get_text()
            if hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = False

    exclude_modules = resolve_gemma4_lora_exclusions(base_model, target_modules, exclude_non_text_towers=True)
    lora_config = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=list(target_modules),
        exclude_modules=exclude_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)

    if gradient_checkpointing:
        enable_inputs = getattr(peft_model, "enable_input_require_grads", None)
        if callable(enable_inputs):
            enable_inputs()
        gc_enable = getattr(peft_model, "gradient_checkpointing_enable", None)
        if callable(gc_enable):
            gc_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    non_text_trainable = [n for n in trainable_names if _is_non_text_tower_path(n)]
    if non_text_trainable:
        raise RuntimeError(
            f"Safety gate tripped: non-text parameters became trainable: {non_text_trainable[:5]}"
        )
    if not trainable_names:
        raise RuntimeError("Safety gate tripped: 0 trainable LoRA parameters after get_peft_model()")

    trainable_count = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in peft_model.parameters())
    meta = {
        "trainable_params": int(trainable_count),
        "total_params": int(total_count),
        "trainable_pct": round(100.0 * trainable_count / max(total_count, 1), 4),
        "exclude_modules_count": len(exclude_modules),
        "exclude_modules": exclude_modules,
    }
    return peft_model, meta


def _load_gemma4_base_and_tokenizer(
    cfg: Mapping[str, Any] | Any,
    *,
    token: str | None = None,
    allow_unsafe_vram: bool = False,
) -> tuple[nn.Module, Any, VramBreakdown, bool, str, torch.dtype]:
    """Load base Gemma 4 26B-A4B bf16 model and tokenizer with wide-head SDPA patch applied."""
    vram = validate_vram_budget(cfg, allow_unsafe_vram=allow_unsafe_vram)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sdpa_patched = patch_sdpa_for_wide_heads()

    transformers = importlib.import_module("transformers")
    model_id = str(_cfg_get(cfg, "model_name_or_path", DEFAULT_MODEL_ID))
    pad_token_str = str(_cfg_get(cfg, "pad_token", "<pad>"))

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, token=token)
    if pad_token_str and pad_token_str in tokenizer.get_vocab():
        tokenizer.pad_token = pad_token_str
    elif tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": str(_cfg_get(cfg, "attn_implementation", "sdpa")),
        "token": token,
    }
    if use_cuda:
        load_kwargs["device_map"] = {"": 0}

    try:
        base_model = transformers.AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    except Exception as exc:
        logger.info(
            "AutoModelForImageTextToText unavailable for %s (%s); falling back to AutoModelForCausalLM.",
            model_id,
            exc,
        )
        base_model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    return base_model, tokenizer, vram, sdpa_patched, model_id, dtype


def set_model_use_cache(model: nn.Module, enabled: bool) -> dict[str, bool | None]:
    """Set `use_cache` on both top-level `config` and nested `text_config`, returning previous values."""
    base = unwrap_base_model(model)
    cfg = getattr(base, "config", None)
    prev: dict[str, bool | None] = {"config": None, "text_config": None}
    if cfg is None:
        return prev
    if hasattr(cfg, "use_cache"):
        prev["config"] = cfg.use_cache
        cfg.use_cache = enabled
    text_cfg = None
    get_text = getattr(cfg, "get_text_config", None)
    if callable(get_text):
        text_cfg = get_text()
    elif getattr(cfg, "text_config", None) is not None:
        text_cfg = cfg.text_config
    if text_cfg is not None and text_cfg is not cfg and hasattr(text_cfg, "use_cache"):
        prev["text_config"] = text_cfg.use_cache
        text_cfg.use_cache = enabled
    return prev


def restore_model_use_cache(model: nn.Module, prev: Mapping[str, bool | None]) -> None:
    """Restore previous `use_cache` flags saved by `set_model_use_cache`."""
    base = unwrap_base_model(model)
    cfg = getattr(base, "config", None)
    if cfg is None:
        return
    if prev.get("config") is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = prev["config"]
    text_cfg = None
    get_text = getattr(cfg, "get_text_config", None)
    if callable(get_text):
        text_cfg = get_text()
    elif getattr(cfg, "text_config", None) is not None:
        text_cfg = cfg.text_config
    if prev.get("text_config") is not None and text_cfg is not None and text_cfg is not cfg and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = prev["text_config"]


def load_gemma4_for_inference(
    cfg: Mapping[str, Any] | Any,
    *,
    token: str | None = None,
    allow_unsafe_vram: bool = False,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load base Gemma 4 26B-A4B in bf16 for fast KV-cached Mode A rollouts (no LoRA, no GC overhead)."""
    base_model, tokenizer, vram, sdpa_patched, model_id, dtype = _load_gemma4_base_and_tokenizer(
        cfg, token=token, allow_unsafe_vram=allow_unsafe_vram
    )
    set_model_use_cache(base_model, True)
    base_model.eval()
    _, _, softcap, logit_scale = extract_text_backbone_and_head(base_model)
    meta = {
        "model_id": model_id,
        "dtype": str(dtype),
        "mode": "inference",
        "sdpa_patched": sdpa_patched,
        "final_logit_softcapping": softcap,
        "logit_scale": logit_scale,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "vram_estimate": vram.to_dict(),
    }
    return base_model, tokenizer, meta


def load_gemma4_for_training(
    cfg: Mapping[str, Any] | Any,
    *,
    token: str | None = None,
    allow_unsafe_vram: bool = False,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load Gemma 4 26B-A4B in bf16 with wide-head SDPA patch, text-only LoRA, and gradient checkpointing."""
    base_model, tokenizer, vram, sdpa_patched, model_id, dtype = _load_gemma4_base_and_tokenizer(
        cfg, token=token, allow_unsafe_vram=allow_unsafe_vram
    )

    peft_model, lora_meta = apply_gemma4_lora(
        base_model,
        lora_r=int(_cfg_get(cfg, "lora_r", 32)),
        lora_alpha=int(_cfg_get(cfg, "lora_alpha", 64)),
        lora_dropout=float(_cfg_get(cfg, "lora_dropout", 0.0)),
        target_modules=_cfg_get(cfg, "lora_target_modules", ("q_proj", "k_proj", "v_proj", "o_proj")),
        disable_dropout=bool(_cfg_get(cfg, "disable_dropout", True)),
        gradient_checkpointing=bool(_cfg_get(cfg, "gradient_checkpointing", True)),
    )
    _, _, softcap, logit_scale = extract_text_backbone_and_head(peft_model)

    meta = {
        **lora_meta,
        "model_id": model_id,
        "dtype": str(dtype),
        "mode": "training",
        "sdpa_patched": sdpa_patched,
        "final_logit_softcapping": softcap,
        "logit_scale": logit_scale,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "vram_estimate": vram.to_dict(),
    }
    return peft_model, tokenizer, meta


MIN_TRANSFORMERS_VERSION: tuple[int, int, int] = (5, 5, 0)


def _parse_version_tuple(version_str: str) -> tuple[int, int, int] | None:
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version_str)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def _package_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _disk_free_gib(path: Path) -> float:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return round(usage.free / (1024.0**3), 2)


def run_preflight_checks(
    cfg: Mapping[str, Any] | Any,
    *,
    require_gpu: bool = False,
    check_hf_access: bool = False,
    token: str | None = None,
    output_dir: Path | None = None,
    drive_dir: Path | None = None,
    allow_unsafe_vram: bool = False,
) -> dict[str, Any]:
    """Run non-destructive Colab H100 preflight checks (GPU, VRAM budget, packages, disk, HF auth)."""
    errors: list[str] = []
    warnings_list: list[str] = []

    try:
        vram = validate_vram_budget(cfg, allow_unsafe_vram=allow_unsafe_vram)
        vram_ok = True
    except ValueError as exc:
        vram = estimate_h100_vram_gib(cfg)
        vram_ok = False
        errors.append(str(exc))

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    gpu_vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2) if cuda_available else 0.0
    )
    if require_gpu:
        if not cuda_available:
            errors.append("CUDA GPU required but torch.cuda.is_available() is False.")
        elif gpu_vram_gib < 75.0:
            errors.append(
                f"GPU {gpu_name!r} has only {gpu_vram_gib:.1f} GiB VRAM; Gemma 4 26B-A4B bf16 requires an 80GB H100."
            )
    elif not cuda_available:
        warnings_list.append("Running preflight in CPU mode (CUDA unavailable).")

    packages = {
        pkg: _package_version(pkg)
        for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "yaml", "huggingface_hub")
    }
    for req_pkg in ("torch", "transformers", "peft", "yaml"):
        if packages[req_pkg] is None:
            errors.append(f"Missing required Python package: {req_pkg}")
    tf_ver_str = packages.get("transformers")
    if tf_ver_str is not None:
        parsed_tf = _parse_version_tuple(tf_ver_str)
        if parsed_tf is None or parsed_tf < MIN_TRANSFORMERS_VERSION:
            errors.append(
                f"transformers>={'.'.join(map(str, MIN_TRANSFORMERS_VERSION))} is required for Gemma 4 "
                f"(found {tf_ver_str!r})."
            )
    if packages["bitsandbytes"] is None:
        warnings_list.append("bitsandbytes not installed; trainer will fall back to standard torch.optim.AdamW.")

    hf_home = os.environ.get("HF_HOME", "")
    if "/drive/" in hf_home.lower() or "mydrive" in hf_home.lower():
        errors.append(
            f"HF_HOME={hf_home!r} points inside Google Drive! Never cache ~52GB Gemma 4 weights on Drive."
        )

    out_path = output_dir if output_dir is not None else Path(_cfg_get(cfg, "output_dir", "/tmp/colab_h100_run"))
    local_free_gib = _disk_free_gib(out_path)
    if require_gpu and local_free_gib < 70.0:
        warnings_list.append(
            f"Local disk free space at {out_path} is {local_free_gib:.1f} GiB (recommend >= 70 GiB for Gemma 4 cache)."
        )

    drive_free_gib: float | None = None
    if drive_dir is not None:
        drive_free_gib = _disk_free_gib(drive_dir)
        if drive_free_gib < 2.0:
            warnings_list.append(f"Drive mirror dir {drive_dir} has only {drive_free_gib:.2f} GiB free.")

    hf_access_status = "skipped"
    if check_hf_access:
        model_id = str(_cfg_get(cfg, "model_name_or_path", DEFAULT_MODEL_ID))
        try:
            hf_hub = importlib.import_module("huggingface_hub")
            api = hf_hub.HfApi(token=token)
            info = api.model_info(model_id)
            hf_access_status = f"ok:{getattr(info, 'id', model_id)}"
        except Exception as exc:
            hf_access_status = f"error:{type(exc).__name__}"
            errors.append(
                f"Cannot access gated model {model_id!r} on Hugging Face ({type(exc).__name__}). "
                "Verify HF_TOKEN in Colab Secrets and accept the Gemma 4 license on huggingface.co."
            )

    return {
        "ok": len(errors) == 0,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gib": gpu_vram_gib,
        "vram_budget_ok": vram_ok,
        "vram_estimate": vram.to_dict(),
        "packages": packages,
        "local_disk_free_gib": local_free_gib,
        "drive_disk_free_gib": drive_free_gib,
        "hf_access": hf_access_status,
        "warnings": warnings_list,
        "errors": errors,
    }
