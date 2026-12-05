"""Pure-math Halo 1.3.0 Offline GRPO objective, tokenization, collation, and dual-chunked log-probs.

Implements exact mathematical parity with `halo/trainers/grpo/objective/offline_loss.py`,
`halo/trainers/grpo/objective/advantages.py`, `halo/trainers/grpo/objective/logratio.py`,
`halo/kernels/head_logprobs.py`, `halo/data/pipeline/prompt_completion.py`, and
`halo/data/collators/offline_grpo.py`.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import torch

KL_LOGRATIO_CLAMP: float = 5.0
STD_EPS: float = 1e-4
VALID_LOSS_TYPES: tuple[str, ...] = ("dapo", "grpo", "dr_grpo")
VALID_PG_FORMULATIONS: tuple[str, ...] = ("prob_weighted", "reinforce")
VALID_ADVANTAGE_METHODS: tuple[str, ...] = (
    "z_norm",
    "minmax",
    "quantile_norm",
    "quantile_uniform",
    "robust",
)

_STANDARD_NORMAL = NormalDist(0.0, 1.0)


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average-tie ranks matching `scipy.stats.rankdata(values, method='average')`."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def _z_norm(rewards: np.ndarray) -> np.ndarray:
    reward_std = float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 1.0
    return (rewards - np.mean(rewards)) / (reward_std + STD_EPS)


def _minmax(rewards: np.ndarray) -> np.ndarray:
    reward_min, reward_max = float(np.min(rewards)), float(np.max(rewards))
    if reward_max == reward_min:
        return np.zeros_like(rewards)
    return 2.0 * (rewards - reward_min) / (reward_max - reward_min) - 1.0


def _quantile_norm(rewards: np.ndarray) -> np.ndarray:
    uniform_scores = (_rankdata_average(rewards) - 0.5) / len(rewards)
    return np.asarray([_STANDARD_NORMAL.inv_cdf(float(u)) for u in uniform_scores], dtype=np.float64)


def _quantile_uniform(rewards: np.ndarray) -> np.ndarray:
    if len(rewards) == 1 or bool(np.all(rewards == rewards[0])):
        return np.zeros(len(rewards), dtype=np.float64)
    uniform_scores = (_rankdata_average(rewards) - 1.0) / (len(rewards) - 1.0)
    return 2.0 * uniform_scores - 1.0


def _robust(rewards: np.ndarray) -> np.ndarray:
    q75, q25 = np.percentile(rewards, [75, 25])
    iqr = float(q75 - q25)
    return np.zeros_like(rewards) if iqr == 0.0 else (rewards - np.median(rewards)) / iqr


_ADVANTAGE_METHODS = {
    "z_norm": _z_norm,
    "minmax": _minmax,
    "quantile_norm": _quantile_norm,
    "quantile_uniform": _quantile_uniform,
    "robust": _robust,
}


def validate_best_completion_emphasis(best_completion_emphasis: float | str) -> float | str:
    """Validate Halo's `best_completion_emphasis` setting (0.0, >1.0, or 'auto')."""
    if isinstance(best_completion_emphasis, str):
        if best_completion_emphasis != "auto":
            raise ValueError(
                f"best_completion_emphasis must be 'auto', 0.0, or > 1.0, got {best_completion_emphasis!r}"
            )
        return best_completion_emphasis
    if isinstance(best_completion_emphasis, bool):
        raise ValueError(f"best_completion_emphasis cannot be a bool, got {best_completion_emphasis!r}")
    val = float(best_completion_emphasis)
    if not math.isfinite(val):
        raise ValueError(f"best_completion_emphasis must be finite, got {best_completion_emphasis!r}")
    if val != 0.0 and not val > 1.0:
        raise ValueError(
            f"best_completion_emphasis must be 0.0 (off), > 1.0 (boost), or 'auto', got {val}. "
            "Values in (0.0, 1.0] and negative values are rejected as silent no-ops."
        )
    return val


def compute_advantages(
    rewards: Sequence[float],
    method: str = "minmax",
    best_completion_emphasis: float | str = 1.5,
) -> list[float]:
    """Compute Halo 1.3.0 group-relative advantages with optional best-completion emphasis, clipped to [-10, 10]."""
    if method not in _ADVANTAGE_METHODS:
        raise ValueError(f"Unknown advantage_method {method!r}; supported: {list(VALID_ADVANTAGE_METHODS)}")
    emphasis = validate_best_completion_emphasis(best_completion_emphasis)
    rewards_array = np.asarray(rewards, dtype=np.float64)
    if rewards_array.size == 0:
        return []
    if not bool(np.all(np.isfinite(rewards_array))):
        raise ValueError(f"Non-finite reward in completion group: {list(rewards)}")

    advantages = _ADVANTAGE_METHODS[method](rewards_array)
    if len(rewards_array) > 1:
        if emphasis == "auto":
            reward_std = float(np.std(rewards_array))
            emphasis_factor = 3.0 + 2.0 * reward_std / (1.0 + reward_std)
        else:
            emphasis_factor = float(emphasis)
        if emphasis_factor > 1.0:
            advantages[rewards_array == np.max(rewards_array)] *= emphasis_factor

    return np.clip(advantages, -10.0, 10.0).tolist()


def scheduled_min_log_prob(
    global_step: int,
    total_steps: int,
    min_log_prob: float | None,
    initial_min_log_prob: float | None,
) -> float | None:
    """Linearly interpolate `min_log_prob` from `initial_min_log_prob` to `min_log_prob` matching Halo's callback."""
    if initial_min_log_prob is not None and min_log_prob is None:
        raise ValueError("initial_min_log_prob requires min_log_prob to be set")
    if min_log_prob is not None:
        final_val = float(min_log_prob)
        if not math.isfinite(final_val) or final_val >= 0.0:
            raise ValueError(f"min_log_prob must be finite and < 0, got {min_log_prob!r}")
    else:
        return None
    if initial_min_log_prob is None:
        return final_val
    init_val = float(initial_min_log_prob)
    if not math.isfinite(init_val) or init_val >= 0.0:
        raise ValueError(f"initial_min_log_prob must be finite and < 0, got {initial_min_log_prob!r}")
    progress = min(max(int(global_step), 0) / max(int(total_steps), 1), 1.0)
    return float(init_val + (final_val - init_val) * progress)


def clamp_negative_advantage_logps(
    token_logps: torch.Tensor,
    advantages: torch.Tensor,
    min_log_prob: float | None,
) -> torch.Tensor:
    """Floor log-probabilities at `min_log_prob` strictly on negative-advantage rows."""
    if min_log_prob is None:
        return token_logps
    return torch.where((advantages < 0).unsqueeze(1), token_logps.clamp(min=min_log_prob), token_logps)


def clamp_ref_logps(ref_logps: torch.Tensor, policy_logps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cap `ref_logps` at `policy_logps + KL_LOGRATIO_CLAMP` (caller MUST pass detached `policy_logps`)."""
    ceiling = policy_logps + KL_LOGRATIO_CLAMP
    return torch.minimum(ref_logps, ceiling), ref_logps > ceiling


def compute_offline_grpo_per_token_loss(
    token_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    policy_gradient_formulation: str = "prob_weighted",
    kl_beta: float = 0.06,
    ref_logps: torch.Tensor | None = None,
    min_log_prob: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Halo 1.3.0 per-token Offline GRPO loss (`prob_weighted` or `reinforce` + Schulman `k3` KL)."""
    if policy_gradient_formulation not in VALID_PG_FORMULATIONS:
        raise ValueError(
            f"Unknown policy_gradient_formulation {policy_gradient_formulation!r}; "
            f"supported: {list(VALID_PG_FORMULATIONS)}"
        )
    if not math.isfinite(kl_beta) or kl_beta < 0.0:
        raise ValueError(f"kl_beta must be finite and >= 0, got {kl_beta!r}")
    if token_logps.dim() != 2:
        raise ValueError(f"token_logps must be 2D [B, T], got shape {tuple(token_logps.shape)}")
    if advantages.dim() != 1 or advantages.size(0) != token_logps.size(0):
        raise ValueError(
            f"advantages must be 1D [B] matching token_logps batch {token_logps.size(0)}, "
            f"got shape {tuple(advantages.shape)}"
        )
    if kl_beta != 0.0:
        if ref_logps is None:
            raise ValueError("kl_beta > 0 requires ref_logps")
        if ref_logps.shape != token_logps.shape:
            raise ValueError(
                f"ref_logps shape {tuple(ref_logps.shape)} must match token_logps shape {tuple(token_logps.shape)}"
            )

    logps_unclamped = token_logps.float()
    adv = advantages.to(device=logps_unclamped.device, dtype=torch.float32)
    logps_c = clamp_negative_advantage_logps(logps_unclamped, adv, min_log_prob)

    weights = torch.exp(logps_c) if policy_gradient_formulation == "prob_weighted" else logps_c
    per_token_loss = -(weights * adv.unsqueeze(1))
    sample_values: dict[str, torch.Tensor] = {
        "logps": logps_c,
        "logps_unclamped": logps_unclamped,
        "pg_objective": -per_token_loss,
    }

    if kl_beta != 0.0 and ref_logps is not None:
        ref_unclamped = ref_logps.to(device=logps_unclamped.device, dtype=torch.float32)
        ref_c = clamp_negative_advantage_logps(ref_unclamped, adv, min_log_prob)
        # Detach policy log-probs so the ceiling does not zero the KL gradient on clamped tokens.
        ref_clamped, kl_clamped = clamp_ref_logps(ref_c, logps_c.detach())
        diff = ref_clamped - logps_c
        per_token_kl = torch.exp(diff) - diff - 1.0
        per_token_loss = per_token_loss + float(kl_beta) * per_token_kl
        sample_values |= {
            "kl": per_token_kl,
            "ref_logps": ref_clamped,
            "ref_logps_unclamped": ref_unclamped,
            "kl_clamped": kl_clamped,
        }

    return per_token_loss, sample_values


def resolve_loss_divisor(normalizer: torch.Tensor) -> torch.Tensor:
    """Return `normalizer`, substituting 1.0 ONLY when `normalizer == 0` (values in (0, 1) are real)."""
    return torch.where(normalizer == 0, torch.ones_like(normalizer), normalizer)


def compute_offline_loss_numerator(
    per_token_loss: torch.Tensor,
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str = "dapo",
) -> torch.Tensor:
    """Compute row-local weighted numerator matching `halo/trainers/grpo/objective/offline_loss.py`."""
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unknown loss_type {loss_type!r}; supported: {list(VALID_LOSS_TYPES)}")
    if per_token_loss.shape != supervised_mask.shape or per_token_loss.size(0) != group_sizes.numel():
        raise ValueError("Offline loss needs one supervision mask and group size per token row")
    if bool((group_sizes <= 0).any()):
        raise ValueError("group_sizes must be strictly positive")

    group_weights = 1.0 / group_sizes.to(device=per_token_loss.device, dtype=torch.float32)
    mask_f = supervised_mask.to(device=per_token_loss.device, dtype=torch.float32)
    weighted = per_token_loss.float() * group_weights.unsqueeze(1) * mask_f
    if loss_type == "grpo":
        row_sums = weighted.sum(dim=1, dtype=torch.float32)
        row_counts = mask_f.sum(dim=1, dtype=torch.float32).clamp(min=1.0)
        return (row_sums / row_counts).sum()
    return weighted.sum(dtype=torch.float32)


def compute_offline_loss_normalizer(
    token_counts: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str = "dapo",
    max_completion_length: int | None = None,
) -> torch.Tensor:
    """Compute raw step/batch normalizer matching `halo/trainers/grpo/objective/offline_loss.py`."""
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unknown loss_type {loss_type!r}; supported: {list(VALID_LOSS_TYPES)}")
    if bool((group_sizes <= 0).any()):
        raise ValueError("group_sizes must be strictly positive")
    group_weights = 1.0 / group_sizes.float()
    if loss_type == "grpo":
        return group_weights.sum(dtype=torch.float32)
    if loss_type == "dapo":
        return (token_counts.to(device=group_weights.device, dtype=torch.float32) * group_weights).sum(
            dtype=torch.float32
        )
    if max_completion_length is None or max_completion_length <= 0:
        raise ValueError("dr_grpo requires a positive max_completion_length")
    return group_weights.sum(dtype=torch.float32) * float(max_completion_length)


def compute_dapo_step_denominator(
    microbatches: Sequence[Mapping[str, torch.Tensor]],
    *,
    loss_type: str = "dapo",
    max_completion_length: int | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Precompute exact step-wide denominator across all micro-batches of an optimizer step."""
    if not microbatches:
        raise ValueError("compute_dapo_step_denominator requires at least one microbatch")
    counts = torch.cat([mb["completion_attention_mask"].sum(dim=1, dtype=torch.float32) for mb in microbatches])
    group_sizes = torch.cat([mb["group_size"].to(dtype=torch.float32) for mb in microbatches])
    if device is not None:
        counts = counts.to(device)
        group_sizes = group_sizes.to(device)
    return compute_offline_loss_normalizer(
        counts,
        group_sizes,
        loss_type=loss_type,
        max_completion_length=max_completion_length,
    )


def compute_offline_grpo_loss(
    per_token_loss: torch.Tensor,
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str = "dapo",
    max_completion_length: int | None = None,
    normalizer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute scalar Offline GRPO loss normalized by `normalizer` (or this batch's own normalizer)."""
    numerator = compute_offline_loss_numerator(per_token_loss, supervised_mask, group_sizes, loss_type=loss_type)
    if normalizer is None:
        counts = supervised_mask.to(device=per_token_loss.device, dtype=torch.float32).sum(dim=1)
        normalizer = compute_offline_loss_normalizer(
            counts,
            group_sizes.to(device=per_token_loss.device),
            loss_type=loss_type,
            max_completion_length=max_completion_length,
        )
    else:
        normalizer = normalizer.to(device=per_token_loss.device, dtype=torch.float32)
    return numerator / resolve_loss_divisor(normalizer)


def _apply_head_transform_forward(
    raw: torch.Tensor,
    bias_chunk: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logits = raw
    if bias_chunk is not None:
        logits = logits + bias_chunk
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is None:
        return logits, None
    tanh_val = torch.tanh(logits / softcap)
    return tanh_val * softcap, tanh_val


class _DualChunkedLogprobsFn(torch.autograd.Function):
    """Memory-bounded `(seq_tile, vocab_tile)` fp32 online log-softmax with recompute backward.

    Never materializes the full `[N, V]` logits matrix (saving 6-19 GiB on Gemma 4's 262k vocab).
    Supports Gemma 4's `final_logit_softcapping` in both forward (`cap * tanh(z / cap)`) and
    backward (`*(1 - tanh^2)`).
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        temperature: float,
        logit_scale: float | None,
        softcap: float | None,
        seq_tile: int,
        vocab_tile: int,
    ) -> torch.Tensor:
        device = hidden.device
        n_rows = hidden.size(0)
        vocab_size = weight.size(0)
        inv_t = 1.0 / float(temperature)
        bias_f32 = None if bias is None else bias.detach().float()

        logprobs = torch.zeros((n_rows,), device=device, dtype=torch.float32)
        log_z = torch.zeros((n_rows,), device=device, dtype=torch.float32)

        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            for seq_start in range(0, n_rows, seq_tile):
                seq_end = min(seq_start + seq_tile, n_rows)
                h_chunk = hidden[seq_start:seq_end].float()
                t_chunk = targets[seq_start:seq_end]
                s_len = seq_end - seq_start

                max_old = torch.full((s_len,), float("-inf"), device=device, dtype=torch.float32)
                sum_exp = torch.zeros((s_len,), device=device, dtype=torch.float32)
                target_logit = torch.zeros((s_len,), device=device, dtype=torch.float32)

                for v_start in range(0, vocab_size, vocab_tile):
                    v_end = min(v_start + vocab_tile, vocab_size)
                    w_chunk = weight[v_start:v_end].float()
                    raw = torch.mm(h_chunk, w_chunk.t())
                    b_chunk = None if bias_f32 is None else bias_f32[v_start:v_end]
                    logits, _ = _apply_head_transform_forward(raw, b_chunk, logit_scale, softcap)
                    z = logits * inv_t

                    tile_max = z.amax(dim=-1)
                    max_new = torch.maximum(max_old, tile_max)
                    rescale = torch.exp(max_old - max_new)
                    exps = torch.exp(z - max_new.unsqueeze(-1))
                    sum_exp = sum_exp * rescale + exps.sum(dim=-1)
                    max_old = max_new

                    col = t_chunk - v_start
                    width = v_end - v_start
                    in_tile = (t_chunk >= 0) & (col >= 0) & (col < width)
                    safe_col = col.clamp(0, width - 1)
                    gathered = z.gather(1, safe_col.unsqueeze(-1)).squeeze(-1)
                    target_logit = target_logit + torch.where(in_tile, gathered, 0.0)

                log_z_chunk = max_old + torch.log(sum_exp)
                log_z[seq_start:seq_end] = log_z_chunk
                logprobs[seq_start:seq_end] = torch.where(t_chunk >= 0, target_logit - log_z_chunk, 0.0)

        bias_saved = hidden.new_empty((0,)) if bias is None else bias
        ctx.save_for_backward(hidden, weight, targets, bias_saved, log_z)
        ctx.has_bias = bias is not None
        ctx.temperature = float(temperature)
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.seq_tile = int(seq_tile)
        ctx.vocab_tile = int(vocab_tile)
        return logprobs

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        hidden, weight, targets, bias_saved, log_z = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        device = hidden.device
        n_rows = hidden.size(0)
        vocab_size = weight.size(0)
        inv_t = 1.0 / ctx.temperature
        bias_f32 = None if bias is None else bias.detach().float()

        grad_hidden = torch.zeros(hidden.shape, device=device, dtype=torch.float32) if needs_hidden else None
        grad_weight = torch.zeros(weight.shape, device=device, dtype=torch.float32) if needs_weight else None
        grad_bias = (
            torch.zeros((vocab_size,), device=device, dtype=torch.float32)
            if (bias is not None and needs_bias)
            else None
        )

        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            grad_in = grad_output.float()
            for seq_start in range(0, n_rows, ctx.seq_tile):
                seq_end = min(seq_start + ctx.seq_tile, n_rows)
                h_chunk = hidden[seq_start:seq_end].float()
                t_chunk = targets[seq_start:seq_end]
                log_z_chunk = log_z[seq_start:seq_end]
                g_chunk = torch.where(t_chunk >= 0, grad_in[seq_start:seq_end], 0.0)

                for v_start in range(0, vocab_size, ctx.vocab_tile):
                    v_end = min(v_start + ctx.vocab_tile, vocab_size)
                    width = v_end - v_start
                    w_chunk = weight[v_start:v_end].float()
                    raw = torch.mm(h_chunk, w_chunk.t())
                    b_chunk = None if bias_f32 is None else bias_f32[v_start:v_end]
                    logits, tanh_val = _apply_head_transform_forward(raw, b_chunk, ctx.logit_scale, ctx.softcap)

                    probs = torch.exp(logits * inv_t - log_z_chunk.unsqueeze(-1))
                    col = t_chunk - v_start
                    in_tile = (t_chunk >= 0) & (col >= 0) & (col < width)
                    safe_col = col.clamp(0, width - 1)
                    grad_logits = -g_chunk.unsqueeze(-1) * probs
                    grad_logits.scatter_add_(
                        1,
                        safe_col.unsqueeze(-1),
                        torch.where(in_tile, g_chunk, 0.0).unsqueeze(-1),
                    )
                    grad_logits = grad_logits * inv_t
                    if tanh_val is not None:
                        grad_logits = grad_logits * (1.0 - tanh_val.square())
                    if ctx.logit_scale is not None:
                        grad_logits = grad_logits * ctx.logit_scale

                    if grad_hidden is not None:
                        grad_hidden[seq_start:seq_end].addmm_(grad_logits, w_chunk)
                    if grad_weight is not None:
                        grad_weight[v_start:v_end].addmm_(grad_logits.t(), h_chunk)
                    if grad_bias is not None:
                        grad_bias[v_start:v_end].add_(grad_logits.sum(dim=0))

        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def dual_chunked_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
    logit_scale: float | None = None,
    softcap: float | None = None,
    seq_tile: int = 512,
    vocab_tile: int = 16384,
) -> torch.Tensor:
    """Compute fp32 log-probs of `targets` from `hidden` without materializing `[..., V]` logits."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if seq_tile < 1 or vocab_tile < 1:
        raise ValueError(f"seq_tile and vocab_tile must be >= 1, got {seq_tile}, {vocab_tile}")
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0.0):
        raise ValueError(f"softcap must be None or finite > 0, got {softcap!r}")
    if hidden.shape[:-1] != targets.shape:
        raise ValueError(
            f"hidden leading shape {tuple(hidden.shape[:-1])} must match targets shape {tuple(targets.shape)}"
        )
    if weight.dim() != 2 or weight.size(1) != hidden.size(-1):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with hidden dim {hidden.size(-1)}"
        )
    if bias is not None and (bias.dim() != 1 or bias.size(0) != weight.size(0)):
        raise ValueError(f"bias shape {tuple(bias.shape)} incompatible with vocab size {weight.size(0)}")

    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_targets = targets.reshape(-1).to(device=hidden.device, dtype=torch.long)
    vocab_size = weight.size(0)
    if flat_targets.numel() > 0 and bool((flat_targets >= vocab_size).any()):
        max_bad = int(flat_targets.max().item())
        raise ValueError(f"Target token id {max_bad} out of bounds for vocab_size={vocab_size}")
    flat_logps = _DualChunkedLogprobsFn.apply(
        flat_hidden,
        weight,
        flat_targets,
        bias,
        float(temperature),
        logit_scale,
        softcap,
        int(seq_tile),
        int(vocab_tile),
    )
    return flat_logps.reshape(targets.shape)


def drop_degenerate_groups(
    groups: Sequence[Mapping[str, Any]],
    *,
    drop_degenerate: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Validate group schema and drop zero-spread or singleton groups matching `group_rows.py`."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for idx, row in enumerate(groups):
        if "prompt" not in row or "completions" not in row or "rewards" not in row:
            raise ValueError(f"Offline GRPO group {idx} is missing required keys (prompt, completions, rewards)")
        completions = row["completions"]
        rewards = row["rewards"]
        if not isinstance(completions, list) or not isinstance(rewards, list):
            raise ValueError(f"Offline GRPO group {idx}: completions and rewards must be lists")
        if len(completions) != len(rewards):
            raise ValueError(
                f"Offline GRPO group {idx}: {len(completions)} completions != {len(rewards)} rewards"
            )
        for rw in rewards:
            if (
                isinstance(rw, (bool, np.bool_))
                or not isinstance(rw, numbers.Real)
                or not math.isfinite(float(rw))
            ):
                raise ValueError(f"Offline GRPO group {idx}: non-finite reward {rw!r}")
        if drop_degenerate and (len(rewards) < 2 or max(rewards) == min(rewards)):
            dropped += 1
            continue
        kept.append(dict(row))

    if drop_degenerate and not kept:
        raise ValueError(
            "drop_degenerate_groups removed every group: all groups had zero reward spread or < 2 completions."
        )
    return kept, dropped


def _apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _lacks_emitted_bos(ids: list[int], tokenizer: Any) -> bool:
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    probe = list(tokenizer("", add_special_tokens=True)["input_ids"])
    adds_leading_bos = bool(probe) and probe[0] == bos_id
    return adds_leading_bos and (not ids or ids[0] != bos_id)


def _ends_with_terminator(ids: list[int], tokenizer: Any, eos_token_ids: frozenset[int]) -> bool:
    for token_id in reversed(ids):
        if token_id in eos_token_ids:
            return True
        if str(tokenizer.decode([token_id])).strip():
            return False
    return False


def _lacks_terminator(ids: list[int], tokenizer: Any, eos_token_ids: frozenset[int]) -> bool:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        return False
    effective_eos = eos_token_ids if eos_token_ids else frozenset({int(eos_id)})
    return not _ends_with_terminator(ids, tokenizer, effective_eos)


def resolve_eos_token_ids(
    tokenizer: Any,
    model_config: Any = None,
    generation_config: Any = None,
) -> frozenset[int]:
    """Collect valid turn-terminator token IDs without mistaking `pad_token_id` for a terminator."""

    def _as_ids(val: Any) -> set[int]:
        if isinstance(val, int) and not isinstance(val, bool):
            return {val}
        if isinstance(val, (list, tuple)):
            return {v for v in val if isinstance(v, int) and not isinstance(v, bool)}
        return set()

    declared = getattr(model_config, "eos_token_id", None)
    if declared is None:
        declared = getattr(getattr(model_config, "text_config", None), "eos_token_id", None)
    ids = _as_ids(getattr(tokenizer, "eos_token_id", None)) | _as_ids(declared)
    served = _as_ids(getattr(generation_config, "eos_token_id", None)) - ids
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if served and pad_id is not None:
        served.discard(int(pad_id))
    return frozenset(ids | served)


def tokenize_and_pack_group(
    group: Mapping[str, Any],
    group_id: int,
    tokenizer: Any,
    *,
    max_prompt_length: int | None = 2560,
    max_completion_length: int | None = 2048,
    advantage_method: str = "minmax",
    best_completion_emphasis: float | str = 1.5,
    eos_token_ids: frozenset[int] | None = None,
    enable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Render via prefix-split chat template, tokenize with exact Halo bounds, and attach group advantages."""
    prompt = group["prompt"]
    completions = group["completions"]
    rewards = group["rewards"]
    if len(completions) != len(rewards):
        raise ValueError(f"Group {group_id}: {len(completions)} completions != {len(rewards)} rewards")

    advantages = compute_advantages(rewards, method=advantage_method, best_completion_emphasis=best_completion_emphasis)

    if isinstance(prompt, list):
        prompt_text = _apply_chat_template_safe(
            tokenizer,
            prompt,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        completion_texts: list[str] = []
        for comp in completions:
            comp_msgs = comp if isinstance(comp, list) else [{"role": "assistant", "content": str(comp)}]
            full_text = _apply_chat_template_safe(
                tokenizer,
                prompt + comp_msgs,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
            if not full_text.startswith(prompt_text):
                raise ValueError(
                    "Chat template broke the prefix invariant: template(prompt + completion) does not start "
                    "with template(prompt)."
                )
            completion_texts.append(full_text[len(prompt_text) :])
    else:
        prompt_text = str(prompt)
        completion_texts = [str(comp) for comp in completions]

    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    if _lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [int(tokenizer.bos_token_id), *prompt_ids]
    if max_prompt_length is not None and max_prompt_length > 0:
        prompt_ids = prompt_ids[-max_prompt_length:]
    if completions and not prompt_ids:
        raise ValueError(f"Group {group_id}: prompt tokenized to 0 tokens")

    bounded_comp = max_completion_length is not None and max_completion_length > 0
    term_ids = eos_token_ids if eos_token_ids is not None else resolve_eos_token_ids(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    packed: list[dict[str, Any]] = []
    group_size = len(completions)
    for comp_text, advantage, reward in zip(completion_texts, advantages, rewards, strict=True):
        enc_kwargs: dict[str, Any] = {"add_special_tokens": False}
        if bounded_comp and max_completion_length is not None:
            enc_kwargs["truncation"] = True
            enc_kwargs["max_length"] = max_completion_length
        comp_ids = list(tokenizer(comp_text, **enc_kwargs)["input_ids"])
        # Append EOS only before slicing to max_completion_length so truncated completions get no false EOS.
        if eos_id is not None and _lacks_terminator(comp_ids, tokenizer, term_ids):
            comp_ids = [*comp_ids, int(eos_id)]
        if bounded_comp and max_completion_length is not None:
            comp_ids = comp_ids[:max_completion_length]
        packed.append(
            {
                "prompt_input_ids": prompt_ids,
                "completion_input_ids": comp_ids,
                "group_id": int(group_id),
                "group_size": int(group_size),
                "advantage": float(advantage),
                "reward": float(reward),
            }
        )
    return packed


def _pad_1d_tensors(tensors: list[torch.Tensor], padding_value: int, *, side: str) -> torch.Tensor:
    max_len = max(t.numel() for t in tensors)
    out = torch.full((len(tensors), max_len), padding_value, dtype=tensors[0].dtype)
    for idx, tensor in enumerate(tensors):
        length = tensor.numel()
        if side == "left":
            out[idx, max_len - length :] = tensor
        else:
            out[idx, :length] = tensor
    return out


def collate_offline_grpo_batch(features: Sequence[Mapping[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Collate left-padded prompts and right-padded completions matching `OfflineGRPODataCollatorWithPadding`."""
    if not features:
        raise ValueError("Offline GRPO collator requires at least one row per batch")

    prompt_ids_list: list[torch.Tensor] = []
    prompt_mask_list: list[torch.Tensor] = []
    comp_ids_list: list[torch.Tensor] = []
    comp_mask_list: list[torch.Tensor] = []

    for row in features:
        p_ids = list(row["prompt_input_ids"])
        if not p_ids:
            raise ValueError("Offline GRPO collator received an empty prompt_input_ids row")
        p_tensor = torch.tensor(p_ids, dtype=torch.long)
        prompt_ids_list.append(p_tensor)
        prompt_mask_list.append(torch.ones_like(p_tensor))

        c_ids = list(row["completion_input_ids"])
        if not c_ids:
            c_tensor = torch.tensor([pad_token_id], dtype=torch.long)
            c_mask = torch.zeros_like(c_tensor)
        else:
            c_tensor = torch.tensor(c_ids, dtype=torch.long)
            c_mask = torch.ones_like(c_tensor)
        comp_ids_list.append(c_tensor)
        comp_mask_list.append(c_mask)

    return {
        "prompt_input_ids": _pad_1d_tensors(prompt_ids_list, pad_token_id, side="left"),
        "prompt_attention_mask": _pad_1d_tensors(prompt_mask_list, 0, side="left"),
        "completion_input_ids": _pad_1d_tensors(comp_ids_list, pad_token_id, side="right"),
        "completion_attention_mask": _pad_1d_tensors(comp_mask_list, 0, side="right"),
        "group_id": torch.tensor([int(r["group_id"]) for r in features], dtype=torch.long),
        "group_size": torch.tensor([int(r["group_size"]) for r in features], dtype=torch.long),
        "advantage": torch.tensor([float(r["advantage"]) for r in features], dtype=torch.float32),
    }


def join_prompt_completion(batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Join left-padded prompt and right-padded completion into one causal sequence + completion width."""
    completion_ids = batch["completion_input_ids"]
    input_ids = torch.cat([batch["prompt_input_ids"], completion_ids], dim=1)
    attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    return input_ids, attention_mask, int(completion_ids.size(1))
