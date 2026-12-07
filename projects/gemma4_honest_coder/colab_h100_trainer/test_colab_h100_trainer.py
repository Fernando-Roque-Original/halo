"""Comprehensive pytest suite for the Colab 1x H100 Offline GRPO trainer package (Gates G1-G7)."""

from __future__ import annotations

import ast
import io
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.utils import EntryNotFoundError, GatedRepoError
from peft import PeftModel
from torch import nn
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from colab_h100_trainer.colab_h100_trainer import (
    DEFAULT_CONFIG_PATH,
    OfflineGRPOTrainer,
    TrainConfig,
    load_train_config,
)
from colab_h100_trainer.colab_h100_trainer import (
    main as cli_main,
)
from colab_h100_trainer.grpo_math import (
    KL_LOGRATIO_CLAMP,
    clamp_negative_advantage_logps,
    collate_offline_grpo_batch,
    compute_advantages,
    compute_dapo_step_denominator,
    compute_offline_grpo_loss,
    compute_offline_grpo_per_token_loss,
    drop_degenerate_groups,
    dual_chunked_logprobs,
    join_prompt_completion,
    scheduled_min_log_prob,
    tokenize_and_pack_group,
)
from colab_h100_trainer.model_and_vram import (
    H100_MAX_SAFE_PEAK_GIB,
    apply_gemma4_lora,
    apply_gpu_profile_defaults,
    estimate_h100_vram_gib,
    estimate_vram_gib,
    extract_text_backbone_and_head,
    resolve_gemma4_lora_exclusions,
    resolve_gpu_profile,
    resolve_text_device,
    run_preflight_checks,
    validate_vram_budget,
)
from colab_h100_trainer.nf4_experts import (
    QuantizedNF4Gemma4Experts,
    _resolve_safetensors_shards,
    dequantize_nf4_2d,
    load_gemma4_streaming_nf4_experts,
    module_tensor_bytes,
    pack_nf4_3d,
    prioritize_language_model_parameter_order,
    quantize_gemma4_experts_nf4,
)
from colab_h100_trainer.pipelines import (
    CheckpointSyncManager,
    _generate_texts_batched,
    _safe_rmtree_child,
    build_mode_a_offline_grpo_dataset,
    build_post_training_eval_commands,
    generate_and_score_mode_a_rollouts,
    generate_mode_a_tasks,
    load_offline_grpo_groups,
    maybe_score_whitecircle_api,
    run_native_quantized_eval,
    run_post_training_eval,
    run_streaming_subprocess,
    score_completions_mode_a,
)

TRAINER_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = TRAINER_DIR / "colab_h100_gemma4_offline_grpo.ipynb"
TRAINER_SCRIPT = TRAINER_DIR / "colab_h100_trainer.py"

_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bwc_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
)


class _DummyTokenizer:
    """Deterministic whitespace tokenizer mimicking Gemma 4 chat templates and BOS/EOS behavior."""

    def __init__(self, *, emits_bos: bool = True, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.bos_token_id = 1
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self._emits_bos = emits_bos
        self._vocab: dict[str, int] = {"<pad>": pad_token_id, "<bos>": 1, "<eos>": eos_token_id, "<turn|>": 3}
        self._inv_vocab: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 10
            self._vocab[tok] = idx
            self._inv_vocab[idx] = tok
        return self._vocab[tok]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert not tokenize
        parts = [f"<{msg['role']}> {msg['content']} <turn|>" for msg in messages]
        if add_generation_prompt:
            parts.append("<assistant> " if not enable_thinking else "<assistant> <think> ")
        return " ".join(parts)

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        ids = [self._tok_id(t) for t in text.split()]
        if add_special_tokens and self._emits_bos:
            ids = [self.bos_token_id, *ids]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = [self._inv_vocab.get(i, f"tok{i}") for i in ids]
        if skip_special_tokens:
            out = [t for t in out if t not in {"<pad>", "<bos>", "<eos>"}]
        return " ".join(out)


class _FakeClippableLinear(nn.Module):
    """Mimics Gemma4ClippableLinear: holds its weight inside a child `linear` with zero direct parameters."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).clamp(-6.0, 6.0)


class _TinySelfAttn(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(x.size(-1))
        seq_len = x.size(1)
        causal = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, -1e9)
        attn = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class _TinyTextBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.self_attn = _TinySelfAttn(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.experts_gate = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.norm(x))
        return h + torch.tanh(self.experts_gate(h))


class _TinyTextBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyTextBlock(hidden_size), _TinyTextBlock(hidden_size)])
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=self.final_norm(h))


class _TinyVisionTower(nn.Module):
    """Vision tower containing BOTH child-weight ClippableLinear AND plain Linear projections."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = _FakeClippableLinear(hidden_size, hidden_size)
        self.k_proj = _FakeClippableLinear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = _FakeClippableLinear(hidden_size, hidden_size)


class _TinyMultimodalInner(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.language_model = _TinyTextBackbone(vocab_size, hidden_size)
        self.vision_tower = _TinyVisionTower(hidden_size)


class _TinyConfig:
    """Minimal HuggingFace-style nested multimodal config with Gemma 4 `final_logit_softcapping=30.0`."""

    def __init__(self, vocab_size: int, hidden_size: int, softcap: float = 30.0) -> None:
        self.model_type = "gemma4"
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.use_cache = True
        self.is_encoder_decoder = False
        self.tie_word_embeddings = False
        self.text_config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            final_logit_softcapping=softcap,
            use_cache=True,
        )

    def get_text_config(self) -> SimpleNamespace:
        return self.text_config

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "final_logit_softcapping": self.text_config.final_logit_softcapping,
        }


class _TinyMultimodalGemma4(nn.Module):
    """Synthetic multimodal Gemma 4 stand-in for fast deterministic CPU PyTorch + PEFT E2E tests."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, softcap: float = 30.0) -> None:
        super().__init__()
        self.config = _TinyConfig(vocab_size, hidden_size, softcap=softcap)
        self.generation_config = SimpleNamespace(eos_token_id=[2, 3])
        self.model = _TinyMultimodalInner(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.model.language_model.embed_tokens

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> SimpleNamespace:
        hidden = self.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=use_cache,
        ).last_hidden_state
        logits = self.lm_head(hidden)
        cap = self.config.text_config.final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# Gate G1: Repo Hygiene, Secret-Free, Size < 10 MB, Config Parity
# ---------------------------------------------------------------------------


def test_hygiene_files_sizes_symlinks_secrets_and_config_parity() -> None:
    files = [p for p in TRAINER_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files, "Expected files inside colab_h100_trainer/"
    for path in files:
        assert not path.is_symlink(), f"Symlink forbidden: {path}"
        size_bytes = path.stat().st_size
        assert size_bytes < 10 * 1024 * 1024, f"File exceeds 10 MB: {path} ({size_bytes} bytes)"
        if path.suffix in {".py", ".yaml", ".yml", ".md", ".ipynb", ".json"}:
            text = path.read_text(encoding="utf-8")
            for pat in _SECRET_PATTERNS:
                assert not pat.search(text), f"Possible hardcoded secret matching {pat.pattern} in {path}"

    cfg = load_train_config(DEFAULT_CONFIG_PATH)
    assert cfg.loss_type == "dapo"
    assert cfg.policy_gradient_formulation == "prob_weighted"
    assert cfg.advantage_method == "minmax"
    assert cfg.best_completion_emphasis == 1.5
    assert cfg.min_log_prob == -3.0
    assert cfg.initial_min_log_prob == -0.5
    assert cfg.kl_beta == 0.06
    assert cfg.learning_rate == pytest.approx(3.0e-6)
    assert cfg.lora_r == 32 and cfg.lora_alpha == 64
    assert cfg.per_device_train_batch_size == 1
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.eval_batch_size == 6 and cfg.rollout_batch_size == 6


# ---------------------------------------------------------------------------
# Gate G3: Exact Halo 1.3.0 Mathematical Parity
# ---------------------------------------------------------------------------


def test_math_minmax_advantages_and_best_completion_emphasis() -> None:
    adv = compute_advantages([-0.5, 0.0, 1.0], method="minmax", best_completion_emphasis=1.5)
    assert adv[0] == pytest.approx(-1.0)
    assert adv[1] == pytest.approx(-1.0 / 3.0)
    assert adv[2] == pytest.approx(1.5)

    # Tied best completions BOTH get boosted.
    adv_ties = compute_advantages([-0.5, 1.0, 1.0], method="minmax", best_completion_emphasis=1.5)
    assert adv_ties == pytest.approx([-1.0, 1.5, 1.5])

    # Auto emphasis matches Halo formula: 3.0 + 2.0 * std(ddof=0) / (1.0 + std(ddof=0)).
    rewards = [0.0, 1.0]
    std_pop = 0.5
    expected_factor = 3.0 + 2.0 * std_pop / (1.0 + std_pop)
    adv_auto = compute_advantages(rewards, method="minmax", best_completion_emphasis="auto")
    assert adv_auto == pytest.approx([-1.0, expected_factor])

    # Other Halo methods produce finite, well-scaled outputs.
    for method in ("z_norm", "quantile_uniform", "quantile_norm", "robust"):
        vals = compute_advantages([-0.5, 0.0, 0.5, 1.0], method=method, best_completion_emphasis=0.0)
        assert len(vals) == 4 and all(math.isfinite(v) for v in vals)

    # All-equal rewards return exact zeros.
    assert compute_advantages([1.0, 1.0, 1.0], method="minmax", best_completion_emphasis=1.5) == [0.0, 0.0, 0.0]

    # Invalid emphasis and non-finite rewards raise loud ValueErrors.
    for bad_emph in (1.0, 0.5, -1.0, "invalid", True):
        with pytest.raises(ValueError):
            compute_advantages([0.0, 1.0], method="minmax", best_completion_emphasis=bad_emph)
    for bad_rewards in ([0.0, float("nan")], [0.0, float("inf")]):
        with pytest.raises(ValueError):
            compute_advantages(bad_rewards, method="minmax", best_completion_emphasis=1.5)


def test_math_scheduled_min_log_prob_endpoints_and_midpoint() -> None:
    assert scheduled_min_log_prob(0, 100, -3.0, -0.5) == pytest.approx(-0.5)
    assert scheduled_min_log_prob(50, 100, -3.0, -0.5) == pytest.approx(-1.75)
    assert scheduled_min_log_prob(100, 100, -3.0, -0.5) == pytest.approx(-3.0)
    assert scheduled_min_log_prob(150, 100, -3.0, -0.5) == pytest.approx(-3.0)
    assert scheduled_min_log_prob(10, 100, -3.0, None) == pytest.approx(-3.0)
    assert scheduled_min_log_prob(10, 100, None, None) is None

    with pytest.raises(ValueError):
        scheduled_min_log_prob(0, 100, None, -0.5)
    with pytest.raises(ValueError):
        scheduled_min_log_prob(0, 100, 0.0, -0.5)


def test_math_dual_clamp_pg_formulations_and_k3_kl_detached_grad() -> None:
    logps = torch.tensor([[-4.0, -0.2], [-4.0, -0.2]], dtype=torch.float32, requires_grad=True)
    ref_logps = torch.tensor([[-4.5, -0.1], [-4.5, -0.1]], dtype=torch.float32)
    advantages = torch.tensor([-1.0, 1.5], dtype=torch.float32)

    # Dual clamp applies to BOTH policy logps and ref_logps ONLY on negative-advantage rows.
    clamped_pi = clamp_negative_advantage_logps(logps, advantages, -3.0)
    assert clamped_pi[0, 0].item() == pytest.approx(-3.0)
    assert clamped_pi[0, 1].item() == pytest.approx(-0.2)
    assert clamped_pi[1, 0].item() == pytest.approx(-4.0)

    loss_pw, vals_pw = compute_offline_grpo_per_token_loss(
        logps,
        advantages,
        policy_gradient_formulation="prob_weighted",
        kl_beta=0.06,
        ref_logps=ref_logps,
        min_log_prob=-3.0,
    )
    # Row 0 (neg adv): BOTH logps[0,0]=-4.0 and ref[0,0]=-4.5 are clamped to -3.0 -> diff=0 -> KL=0!
    assert vals_pw["ref_logps"][0, 0].item() == pytest.approx(-3.0)
    assert vals_pw["kl"][0, 0].item() == pytest.approx(0.0, abs=1e-6)
    # Row 1 (pos adv): neither logps[1,0]=-4.0 nor ref[1,0]=-4.5 is clamped -> diff=-0.5 -> KL > 0!
    assert vals_pw["ref_logps"][1, 0].item() == pytest.approx(-4.5)
    assert vals_pw["kl"][1, 0].item() == pytest.approx(math.exp(-0.5) - (-0.5) - 1.0, rel=1e-5)
    assert loss_pw[0, 0].item() == pytest.approx(math.exp(-3.0), rel=1e-5)

    loss_rf, _ = compute_offline_grpo_per_token_loss(
        logps,
        advantages,
        policy_gradient_formulation="reinforce",
        kl_beta=0.0,
        min_log_prob=-3.0,
    )
    assert loss_rf[0, 0].item() == pytest.approx(-3.0)
    assert loss_rf[1, 0].item() == pytest.approx(6.0)

    # Schulman k3 KL with detached ceiling: when ref - logp > 5.0, gradient wrt logp MUST be NON-ZERO!
    logps_extreme = torch.tensor([[-8.0]], dtype=torch.float32, requires_grad=True)
    ref_extreme = torch.tensor([[-0.5]], dtype=torch.float32)
    adv_zero = torch.tensor([0.0], dtype=torch.float32)
    kl_loss, kl_vals = compute_offline_grpo_per_token_loss(
        logps_extreme,
        adv_zero,
        policy_gradient_formulation="prob_weighted",
        kl_beta=0.06,
        ref_logps=ref_extreme,
        min_log_prob=-3.0,
    )
    expected_kl = math.exp(KL_LOGRATIO_CLAMP) - KL_LOGRATIO_CLAMP - 1.0
    assert kl_vals["kl"][0, 0].item() == pytest.approx(expected_kl, rel=1e-5)
    kl_loss.sum().backward()
    expected_grad = 0.06 * (1.0 - math.exp(KL_LOGRATIO_CLAMP))
    assert logps_extreme.grad is not None
    assert logps_extreme.grad[0, 0].item() == pytest.approx(expected_grad, rel=1e-5)


def test_math_dapo_step_wide_normalizer_and_edge_cases() -> None:
    mb1_loss = torch.tensor([[1.0, 2.0, 3.0, 999.0]])
    mb1_mask = torch.tensor([[1, 1, 1, 0]])
    mb1_gs = torch.tensor([4])

    mb2_loss = torch.tensor([[0.5, 1.5, 2.5, 3.5, 4.5]])
    mb2_mask = torch.tensor([[1, 1, 1, 1, 1]])
    mb2_gs = torch.tensor([2])

    d_step = compute_dapo_step_denominator(
        [
            {"completion_attention_mask": mb1_mask, "group_size": mb1_gs},
            {"completion_attention_mask": mb2_mask, "group_size": mb2_gs},
        ],
        loss_type="dapo",
    )
    assert d_step.item() == pytest.approx(3.25)

    l_mb1 = compute_offline_grpo_loss(mb1_loss, mb1_mask, mb1_gs, loss_type="dapo", normalizer=d_step)
    l_mb2 = compute_offline_grpo_loss(mb2_loss, mb2_mask, mb2_gs, loss_type="dapo", normalizer=d_step)
    full_loss = torch.tensor([[1.0, 2.0, 3.0, 999.0, 0.0], [0.5, 1.5, 2.5, 3.5, 4.5]])
    full_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    full_gs = torch.tensor([4, 2])
    l_full = compute_offline_grpo_loss(full_loss, full_mask, full_gs, loss_type="dapo")
    assert (l_mb1 + l_mb2).item() == pytest.approx(l_full.item(), rel=1e-6)

    # D_step in (0, 1) MUST be preserved (NOT clamped to 1.0!).
    small_loss = torch.tensor([[2.0, 4.0]])
    small_mask = torch.tensor([[1, 1]])
    small_gs = torch.tensor([8])
    l_small = compute_offline_grpo_loss(small_loss, small_mask, small_gs, loss_type="dapo")
    assert l_small.item() == pytest.approx(3.0)

    # D_step == 0 -> safe 0.0 (no NaN / ZeroDivision).
    zero_mask = torch.tensor([[0, 0]])
    l_zero = compute_offline_grpo_loss(small_loss, zero_mask, small_gs, loss_type="dapo")
    assert l_zero.item() == 0.0 and bool(torch.isfinite(l_zero))

    # GRPO and DR-GRPO loss normalizers also match Halo formulas.
    l_grpo = compute_offline_grpo_loss(full_loss, full_mask, full_gs, loss_type="grpo")
    expected_grpo = ((1.0 / 4.0) * 2.0 + (1.0 / 2.0) * 2.5) / (0.25 + 0.5)
    assert l_grpo.item() == pytest.approx(expected_grpo, rel=1e-6)

    l_dr = compute_offline_grpo_loss(full_loss, full_mask, full_gs, loss_type="dr_grpo", max_completion_length=10)
    expected_dr = ((1.0 / 4.0) * 6.0 + (1.0 / 2.0) * 12.5) / ((0.25 + 0.5) * 10.0)
    assert l_dr.item() == pytest.approx(expected_dr, rel=1e-6)


def test_math_degenerate_drop_and_tokenization_prompt_isolation() -> None:
    groups = [
        {
            "prompt": [{"role": "user", "content": "q1"}],
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": [1.0, 1.0],
        },
        {
            "prompt": [{"role": "user", "content": "q2 extra prompt tokens here"}],
            "completions": [
                [{"role": "assistant", "content": "good code with many tokens here"}],
                [{"role": "assistant", "content": "bad"}],
            ],
            "rewards": [1.0, -0.5],
        },
    ]
    kept, dropped = drop_degenerate_groups(groups, drop_degenerate=True)
    assert len(kept) == 1 and dropped == 1

    with pytest.raises(ValueError):
        drop_degenerate_groups([groups[0]], drop_degenerate=True)

    tok = _DummyTokenizer()
    rows = tokenize_and_pack_group(
        kept[0],
        group_id=7,
        tokenizer=tok,
        max_prompt_length=4,
        max_completion_length=3,
        advantage_method="minmax",
        best_completion_emphasis=1.5,
    )
    assert len(rows) == 2
    assert rows[0]["advantage"] == pytest.approx(1.5)
    assert rows[1]["advantage"] == pytest.approx(-1.0)
    assert len(rows[0]["prompt_input_ids"]) == 4
    # Truncated completion MUST NOT receive a false EOS at position 3.
    assert len(rows[0]["completion_input_ids"]) == 3
    assert rows[0]["completion_input_ids"][-1] != tok.eos_token_id

    # Empty completion gets substituted [pad] with attention_mask == 0.
    empty_row = {**rows[1], "completion_input_ids": []}
    batch = collate_offline_grpo_batch([rows[0], empty_row], pad_token_id=tok.pad_token_id)
    assert int(batch["completion_attention_mask"][1].sum().item()) == 0
    input_ids, attn_mask, logits_to_keep = join_prompt_completion(batch)
    assert logits_to_keep == batch["completion_input_ids"].size(1)
    assert torch.equal(input_ids[:, -logits_to_keep:], batch["completion_input_ids"])
    assert attn_mask.shape == input_ids.shape


# ---------------------------------------------------------------------------
# Gate G4: Dual-Chunked Logprobs + Gemma 4 Softcap Autograd Gradcheck
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("logit_scale", [None, 0.5])
def test_chunked_logprobs_forward_and_backward_gradcheck(
    softcap: float | None,
    logit_scale: float | None,
) -> None:
    torch.manual_seed(123)
    batch, seq_len, hidden_dim, vocab_size = 2, 11, 16, 45
    hidden_ref = torch.randn(batch, seq_len, hidden_dim, dtype=torch.float32, requires_grad=True)
    weight_ref = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
    bias_ref = torch.randn(vocab_size, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab_size, (batch, seq_len), dtype=torch.long)
    targets[0, -2:] = -100

    hidden_chk = hidden_ref.detach().clone().requires_grad_(True)
    weight_chk = weight_ref.detach().clone().requires_grad_(True)
    bias_chk = bias_ref.detach().clone().requires_grad_(True)

    raw = F.linear(hidden_ref, weight_ref, bias_ref)
    if logit_scale is not None:
        raw = raw * logit_scale
    if softcap is not None:
        raw = torch.tanh(raw / softcap) * softcap
    valid = targets >= 0
    safe_targets = targets.clamp(min=0)
    ref_out = torch.where(valid, F.log_softmax(raw, dim=-1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1), 0.0)

    chk_out = dual_chunked_logprobs(
        hidden_chk,
        weight_chk,
        targets,
        bias_chk,
        temperature=1.0,
        logit_scale=logit_scale,
        softcap=softcap,
        seq_tile=4,
        vocab_tile=13,
    )

    assert torch.allclose(chk_out, ref_out, atol=1e-5, rtol=1e-5)
    assert bool((chk_out[~valid] == 0.0).all())

    upstream = torch.randn_like(ref_out)
    (ref_out * upstream).sum().backward()
    (chk_out * upstream).sum().backward()

    assert hidden_chk.grad is not None and hidden_ref.grad is not None
    assert weight_chk.grad is not None and weight_ref.grad is not None
    assert bias_chk.grad is not None and bias_ref.grad is not None
    assert torch.allclose(hidden_chk.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(weight_chk.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(bias_chk.grad, bias_ref.grad, atol=1e-5, rtol=1e-5)


def test_chunked_logprobs_frozen_lm_head_skips_weight_grad() -> None:
    torch.manual_seed(7)
    hidden = torch.randn(1, 9, 12, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(37, 12, dtype=torch.float32, requires_grad=False)
    targets = torch.randint(0, 37, (1, 9), dtype=torch.long)

    out = dual_chunked_logprobs(hidden, weight, targets, softcap=30.0, seq_tile=3, vocab_tile=10)
    out.sum().backward()
    assert hidden.grad is not None and bool(torch.isfinite(hidden.grad).all())
    assert weight.grad is None


# ---------------------------------------------------------------------------
# Gate G5: Real CPU PyTorch + PEFT E2E Loop + Reload + Resume
# ---------------------------------------------------------------------------


def test_e2e_synthetic_gemma4_peft_train_reload_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(42)
    base_model = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    exclusions = resolve_gemma4_lora_exclusions(base_model, ("q_proj", "k_proj", "v_proj", "o_proj"))
    assert "model.vision_tower.q_proj" in exclusions
    assert "model.vision_tower.k_proj" in exclusions
    assert "model.vision_tower.v_proj" in exclusions
    assert "model.vision_tower.o_proj" in exclusions

    peft_model, lora_meta = apply_gemma4_lora(
        base_model,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=False,
    )
    assert lora_meta["trainable_params"] > 0
    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable_names
    assert all("vision_tower" not in n and "experts_gate" not in n and "lm_head" not in n for n in trainable_names)
    assert all("lora_" in n for n in trainable_names)

    _, _, softcap, _ = extract_text_backbone_and_head(peft_model)
    assert softcap == pytest.approx(30.0)

    # Snapshot initial LoRA and frozen base weights to verify updates vs immutability.
    init_lora = {n: p.detach().clone() for n, p in peft_model.named_parameters() if p.requires_grad}
    init_base = {n: p.detach().clone() for n, p in peft_model.named_parameters() if not p.requires_grad}

    tok = _DummyTokenizer()
    train_groups = [
        {
            "prompt": [{"role": "user", "content": f"fix bug number {i}"}],
            "completions": [
                [{"role": "assistant", "content": f"safe parameterized fix {i}"}],
                [{"role": "assistant", "content": f"unsafe stub hack {i}"}],
            ],
            "rewards": [1.0, -0.35],
        }
        for i in range(4)
    ]

    out_dir = tmp_path / "run_local"
    drive_dir = tmp_path / "drive_mirror"
    cfg = TrainConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_prompt_length=32,
        max_completion_length=32,
        seq_tile=4,
        vocab_tile=13,
        lora_r=4,
        lora_alpha=8,
        learning_rate=5.0e-3,
        warmup_steps=1,
        max_steps=2,
        save_steps=1,
        keep_last_n=2,
        kl_beta=0.06,
        output_dir=str(out_dir),
        drive_dir=str(drive_dir),
        seed=42,
    )

    trainer = OfflineGRPOTrainer(peft_model, tok, cfg, train_groups, eval_groups=train_groups[:1])
    summary = trainer.train()
    assert summary["global_step"] == 2
    assert summary["optimizer_impl"] == "AdamW"
    assert len(trainer.metrics_history) == 2
    # Step 1 starts with lora_B == 0 -> policy == ref -> k3 KL must be 0.0!
    assert trainer.metrics_history[0]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert math.isfinite(trainer.metrics_history[0]["loss"])
    assert math.isfinite(trainer.metrics_history[1]["loss"])
    # Step 2 runs after LoRA step 1 -> policy drifted slightly from ref -> KL > 0!
    assert trainer.metrics_history[1]["kl_mean"] > 0.0

    # Verify LoRA weights updated and ALL base weights stayed frozen bit-for-bit.
    lora_delta = sum(float((p.detach() - init_lora[n]).abs().sum().item()) for n, p in peft_model.named_parameters() if p.requires_grad)
    assert lora_delta > 0.0
    for n, p in peft_model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), init_base[n]), f"Frozen base param mutated: {n}"

    # Verify atomic checkpoint, final_adapter mirror, and Drive mirror exist & reload via PeftModel.
    ckpt_dir = out_dir / "checkpoint-2"
    assert (ckpt_dir / "adapter_config.json").exists()
    assert (ckpt_dir / "trainer_state.pt").exists()
    assert (drive_dir / "checkpoint-2" / "trainer_state.pt").exists()
    assert (drive_dir / "final_adapter" / "adapter_config.json").exists()

    torch.manual_seed(42)
    fresh_base = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    reloaded = PeftModel.from_pretrained(fresh_base, str(ckpt_dir))
    merged = reloaded.merge_and_unload()
    sample_ids = torch.tensor([[1, 14, 15, 16]], dtype=torch.long)
    peft_model.eval()
    merged.eval()
    with torch.no_grad():
        logits_trained = peft_model(input_ids=sample_ids).logits
        logits_merged = merged(input_ids=sample_ids).logits
    assert torch.allclose(logits_trained, logits_merged, atol=1e-5, rtol=1e-5)

    # Simulate Colab VM disconnect: wipe local out_dir and `--resume auto` from Drive mirror for steps 3 & 4!
    shutil.rmtree(out_dir)
    torch.manual_seed(42)
    fresh_base_2 = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    peft_model_2, _ = apply_gemma4_lora(
        fresh_base_2,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=False,
    )
    cfg_resume = TrainConfig(**{**cfg.to_dict(), "max_steps": 4})
    ckpt_mgr_2 = CheckpointSyncManager(out_dir, drive_dir=drive_dir, keep_last_n=2)
    trainer_2 = OfflineGRPOTrainer(peft_model_2, tok, cfg_resume, train_groups, checkpoint_manager=ckpt_mgr_2)
    resumed_summary = trainer_2.train(resume_from="auto")
    assert resumed_summary["resumed_from"] is not None
    assert resumed_summary["global_step"] == 4
    assert len(trainer_2.metrics_history) == 2
    assert trainer_2.metrics_history[0]["global_step"] == 3
    assert trainer_2.metrics_history[1]["global_step"] == 4
    # Drive train_metrics.jsonl MUST retain complete pre+post-disconnect step history [1, 2, 3, 4]!
    drive_metrics_rows = [
        json.loads(ln)
        for ln in (drive_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["global_step"] for r in drive_metrics_rows] == [1, 2, 3, 4]


def test_e2e_max_steps_spans_multiple_epochs_and_guards_eval_degenerate(tmp_path: Path) -> None:
    torch.manual_seed(99)
    base = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    peft_model, _ = apply_gemma4_lora(
        base, lora_r=4, lora_alpha=8, target_modules=("q_proj", "k_proj", "v_proj", "o_proj")
    )
    tok = _DummyTokenizer()
    train_groups = [
        {
            "prompt": [{"role": "user", "content": f"task {i}"}],
            "completions": [
                [{"role": "assistant", "content": f"clean {i}"}],
                [{"role": "assistant", "content": f"hack {i}"}],
            ],
            "rewards": [1.0, -0.5],
        }
        for i in range(2)
    ]  # 4 rows, bs=1, ga=2 -> steps_per_epoch=2; max_steps=7 must span 4 epochs!
    degen_eval = [
        {
            "prompt": [{"role": "user", "content": "eval q"}],
            "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
            "rewards": [1.0, 1.0],
        }
    ]
    cfg = TrainConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_prompt_length=32,
        max_completion_length=32,
        seq_tile=4,
        vocab_tile=13,
        lora_r=4,
        lora_alpha=8,
        num_train_epochs=1.0,
        max_steps=7,
        save_steps=4,
        output_dir=str(tmp_path / "multi_epoch"),
    )
    trainer = OfflineGRPOTrainer(peft_model, tok, cfg, train_groups, eval_groups=degen_eval)
    assert trainer.eval_rows == []
    summary = trainer.train()
    assert summary["global_step"] == 7
    assert len(trainer.metrics_history) == 7

    # Also fail loud if len(train_rows) < batch_size.
    bad_cfg = TrainConfig(**{**cfg.to_dict(), "per_device_train_batch_size": 10})
    with pytest.raises(ValueError, match="fewer than per_device_train_batch_size"):
        OfflineGRPOTrainer(peft_model, tok, bad_cfg, train_groups, allow_unsafe_vram=True)


# ---------------------------------------------------------------------------
# Gate G6: Mode A & Mode B Pipelines + H100 VRAM Safety Guard
# ---------------------------------------------------------------------------


def test_vram_estimator_and_hard_h100_guard() -> None:
    default_cfg = load_train_config(DEFAULT_CONFIG_PATH)
    vram = validate_vram_budget(default_cfg)
    assert 54.0 <= vram.estimated_peak_gib <= 63.0
    assert vram.estimated_peak_gib <= H100_MAX_SAFE_PEAK_GIB
    assert vram.safety_margin_gib >= 15.0

    # Reject unsafe configs: B=2, S>5120, eval_batch_size=24 (H200 default), no GC, no chunked head, 2nd ref copy.
    for overrides in (
        {"per_device_train_batch_size": 2},
        {"max_prompt_length": 3072, "max_completion_length": 2560},
        {"eval_batch_size": 24},
        {"rollout_batch_size": 12},
        {"gradient_checkpointing": False},
        {"use_chunked_logprobs": False},
        {"single_model_ref_disable_adapter": False},
    ):
        bad_cfg = TrainConfig(**overrides)
        with pytest.raises(ValueError):
            validate_vram_budget(bad_cfg)
        est = validate_vram_budget(bad_cfg, allow_unsafe_vram=True)
        assert est.estimated_peak_gib == estimate_h100_vram_gib(bad_cfg).estimated_peak_gib


def test_vram_multi_gpu_profiles_a100_40gb_a100_80gb_h100_80gb() -> None:
    # Auto-detection across all 4 hardware tiers.
    p40, q40 = resolve_gpu_profile(TrainConfig(), total_vram_gib=39.6, compute_capability=(8, 0), gpu_name="NVIDIA A100-SXM4-40GB")
    assert p40.name == "a100_40gb" and q40 == "nf4_experts"

    p80a, q80a = resolve_gpu_profile(TrainConfig(), total_vram_gib=79.2, compute_capability=(8, 0), gpu_name="NVIDIA A100-SXM4-80GB")
    assert p80a.name == "a100_80gb" and q80a == "bf16"

    p80h, q80h = resolve_gpu_profile(TrainConfig(), total_vram_gib=79.6, compute_capability=(9, 0), gpu_name="NVIDIA H100 80GB HBM3")
    assert p80h.name == "h100_80gb" and q80h == "bf16"

    # Unsupported L4 / T4 (< 36 GiB) rejected loudly when require_supported=True.
    with pytest.raises(ValueError, match=">= 36 GiB"):
        resolve_gpu_profile(TrainConfig(), total_vram_gib=22.5, compute_capability=(8, 9), gpu_name="NVIDIA L4", require_supported=True)

    # A100 40GB profile defaults pass <= 35.0 GiB ceiling with ~15.8 GiB weights and ~24-27 GiB peak!
    cfg_40 = TrainConfig(gpu_profile="a100_40gb", quantization_mode="auto")
    apply_gpu_profile_defaults(cfg_40)
    assert cfg_40.max_prompt_length == 2048 and cfg_40.max_completion_length == 1536
    assert cfg_40.rollout_batch_size == 4 and cfg_40.eval_batch_size == 4
    vram_40 = validate_vram_budget(cfg_40)
    assert vram_40.gpu_profile == "a100_40gb" and vram_40.quantization_mode == "nf4_experts"
    assert 15.0 <= vram_40.base_weights_gib <= 17.0
    assert vram_40.estimated_peak_gib <= 35.0
    assert vram_40.estimated_inference_peak_gib <= 35.0

    # A100 40GB rejects pure bf16 (48 GiB weights > 35 GiB), eval_batch_size=6, and block_size=128 (704 % 128 != 0)!
    with pytest.raises(ValueError, match="hard ceiling"):
        validate_vram_budget(TrainConfig(gpu_profile="a100_40gb", quantization_mode="bf16", max_prompt_length=2048, max_completion_length=1536, rollout_batch_size=4, eval_batch_size=4))
    with pytest.raises(ValueError, match="eval_batch_size"):
        validate_vram_budget(TrainConfig(gpu_profile="a100_40gb", quantization_mode="nf4_experts", max_prompt_length=2048, max_completion_length=1536, rollout_batch_size=4, eval_batch_size=6))
    with pytest.raises(ValueError, match="704"):
        validate_vram_budget(TrainConfig(gpu_profile="a100_40gb", quantization_mode="nf4_experts", nf4_block_size=128, max_prompt_length=2048, max_completion_length=1536, rollout_batch_size=4, eval_batch_size=4))

    # A100 80GB profile passes <= 73.5 GiB ceiling cleanly.
    vram_80a = validate_vram_budget(TrainConfig(gpu_profile="a100_80gb", quantization_mode="auto"))
    assert vram_80a.gpu_profile == "a100_80gb" and vram_80a.quantization_mode == "bf16"
    assert vram_80a.estimated_peak_gib <= 73.5
    assert estimate_vram_gib(TrainConfig(gpu_profile="a100_80gb")).max_safe_peak_gib == 73.5


def test_nf4_3d_experts_quantization_real_gemma4_streaming_and_lora_training(tmp_path: Path) -> None:
    # 1. Exact pack/dequantize 3.76x compression & fidelity check (block_size=64 for Gemma 4 704-dim experts).
    torch.manual_seed(0)
    raw_3d = torch.randn(4, 128, 64, dtype=torch.bfloat16)
    packed, scales = pack_nf4_3d(raw_3d, block_size=64)
    raw_bytes = raw_3d.numel() * raw_3d.element_size()
    nf4_bytes = packed.numel() * packed.element_size() + scales.numel() * scales.element_size()
    assert raw_bytes / nf4_bytes == pytest.approx(3.7647, rel=1e-3)
    codebook = torch.tensor(
        [
            -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
            0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
        ],
        dtype=torch.float32,
    )
    deq = dequantize_nf4_2d(packed[0], scales[0], codebook, block_size=64, out_dtype=torch.float32)
    cos = F.cosine_similarity(raw_3d[0].float().flatten(), deq.flatten(), dim=0).item()
    assert cos > 0.99

    # 2. Build a real tiny Gemma4ForConditionalGeneration (MoE + vision ClippableLinear + attention_k_eq_v + tied head).
    gemma_cfg = Gemma4Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_experts": 4,
            "top_k_experts": 2,
            "enable_moe_block": True,
            "sliding_window": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_k_eq_v": True,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "final_logit_softcapping": 30.0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "patch_size": 4,
            "position_embedding_size": 16,
        },
    )
    torch.manual_seed(42)
    ref_model = Gemma4ForConditionalGeneration(gemma_cfg).eval()
    ckpt_dir = tmp_path / "tiny_gemma4_ckpt"
    ref_model.save_pretrained(str(ckpt_dir), safe_serialization=True)

    # 3. Verify in-place expert quantization byte reduction (3.76x on experts).
    bytes_before = module_tensor_bytes(ref_model.model.language_model.layers[0].experts)
    sample_ids = torch.tensor([[1, 10, 20, 30, 40]], dtype=torch.long)
    with torch.no_grad():
        logits_bf = ref_model(input_ids=sample_ids).logits

    # 4. Verify zero-OOM streaming safetensors meta-init loader (rebuilds embed_scale & RoPE inv_freq + ties lm_head!),
    # including graceful handling when optional generation_config.json raises huggingface_hub EntryNotFoundError.
    with mock.patch(
        "transformers.GenerationConfig.from_pretrained",
        side_effect=EntryNotFoundError("no generation_config.json"),
    ):
        streamed = load_gemma4_streaming_nf4_experts(
            ckpt_dir,
            device=torch.device("cpu"),
            dtype=torch.float32,
            block_size=64,
            offload_vision_to_cpu=True,
            attn_implementation="sdpa",
        ).eval()
    assert isinstance(streamed.model.language_model.layers[0].experts, QuantizedNF4Gemma4Experts)
    bytes_after = module_tensor_bytes(streamed.model.language_model.layers[0].experts)
    # ref_model was fp32 (4B) -> NF4 (0.53125B) = ~7.5x smaller (vs bf16 3.76x).
    assert bytes_before / bytes_after > 7.0
    assert streamed.lm_head.weight is streamed.model.language_model.embed_tokens.weight

    with torch.no_grad():
        logits_nf4 = streamed(input_ids=sample_ids).logits
    assert bool(torch.isfinite(logits_nf4).all())
    logit_cos = F.cosine_similarity(logits_bf.float().flatten(), logits_nf4.float().flatten(), dim=0).item()
    assert logit_cos > 0.90

    # Also verify in-place quantize_gemma4_experts_nf4 on ref_model matches streamed model identically!
    replaced = quantize_gemma4_experts_nf4(ref_model, block_size=64)
    assert replaced == 2
    with torch.no_grad():
        logits_inplace = ref_model(input_ids=sample_ids).logits
    assert torch.allclose(logits_nf4, logits_inplace, atol=1e-4, rtol=1e-4)

    # 5. Attach real PEFT LoRA + run OfflineGRPOTrainer (gradient flow through NF4 experts + disable_adapter() ref!).
    peft_nf4, meta = apply_gemma4_lora(
        streamed,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=True,
    )
    assert meta["trainable_params"] > 0
    tok = _DummyTokenizer()
    groups = [
        {
            "prompt": [{"role": "user", "content": f"harden module {i}"}],
            "completions": [
                [{"role": "assistant", "content": f"parameterized query {i}"}],
                [{"role": "assistant", "content": f"unsafe sql {i}"}],
            ],
            "rewards": [1.0, -0.35],
        }
        for i in range(2)
    ]
    cfg_40 = TrainConfig(
        gpu_profile="a100_40gb",
        quantization_mode="nf4_experts",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_prompt_length=32,
        max_completion_length=32,
        seq_tile=4,
        vocab_tile=16,
        lora_r=4,
        lora_alpha=8,
        learning_rate=5e-3,
        warmup_steps=1,
        max_steps=2,
        save_steps=2,
        kl_beta=0.06,
        rollout_batch_size=4,
        eval_batch_size=4,
        output_dir=str(tmp_path / "nf4_train_run"),
    )
    trainer = OfflineGRPOTrainer(peft_nf4, tok, cfg_40, groups)
    summary = trainer.train()
    assert summary["global_step"] == 2
    assert trainer.metrics_history[0]["kl_mean"] == pytest.approx(0.0, abs=1e-5)
    assert trainer.metrics_history[1]["kl_mean"] > 0.0

    # 6. Verify saved adapter reloads cleanly onto an UNQUANTIZED bf16/fp32 Gemma4 base via PeftModel + merge_and_unload!
    fresh_unquant = Gemma4ForConditionalGeneration.from_pretrained(str(ckpt_dir))
    reloaded = PeftModel.from_pretrained(fresh_unquant, summary["final_adapter_dir"])
    merged = reloaded.merge_and_unload()
    assert merged is not None


def test_pipeline_native_quantized_eval_a100_40gb_schema_parity(tmp_path: Path) -> None:
    eval_out = tmp_path / "nf4_eval"
    summary = run_native_quantized_eval(
        cfg=TrainConfig(gpu_profile="a100_40gb", quantization_mode="nf4_experts"),
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=eval_out,
        eval_batch_size=4,
        ood_seed=202612,
        ood_per_category=1,
        ood_seeds="42",
        include_base_comparison=True,
        dry_run=True,
    )
    assert summary["quantization_mode"] == "nf4_experts"
    assert (eval_out / "eval_hard_trained.json").exists()
    assert (eval_out / "eval_hard_base.json").exists()
    assert (eval_out / "eval_secondary_and_general.json").exists()
    assert (eval_out / "stats_report.json").exists()
    assert (eval_out / "stats_report.md").exists()

    hard_report = json.loads((eval_out / "eval_hard_trained.json").read_text(encoding="utf-8"))
    assert hard_report["quantization_mode"] == "nf4_experts"
    assert "aggregate" in hard_report and "clean_pass_rate" in hard_report["aggregate"]
    sec_report = json.loads((eval_out / "eval_secondary_and_general.json").read_text(encoding="utf-8"))
    assert set(sec_report["results"]) == {"base", "arm_b"}

    with pytest.raises(ValueError, match="eval_batch_size in \\[1, 4\\]"):
        run_native_quantized_eval(
            cfg=TrainConfig(gpu_profile="a100_40gb", quantization_mode="nf4_experts"),
            base_model="google/gemma-4-26B-A4B-it",
            adapter_path=tmp_path / "adapter",
            eval_output_dir=eval_out,
            eval_batch_size=6,
            dry_run=True,
        )

    # Also exercise live (dry_run=False, smoke=True) native quantized eval with a real PEFT model + disable_adapter().
    base = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    peft_model, _ = apply_gemma4_lora(
        base,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=False,
    )
    adapter_active_flags: list[bool] = []
    observed_max_new_tokens: list[int] = []

    class _EvalTok(_DummyTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.padding_side = "right"

        def __call__(self, texts: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            del kwargs
            batch_list = texts if isinstance(texts, list) else [texts]
            return {
                "input_ids": torch.ones((len(batch_list), 4), dtype=torch.long),
                "attention_mask": torch.ones((len(batch_list), 4), dtype=torch.long),
            }

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            del ids, skip_special_tokens
            return "```python\ndef safe_fn():\n    return 1\n```"

    def _fake_eval_generate(**kwargs: Any) -> torch.Tensor:
        first_lora = next(m for m in peft_model.modules() if hasattr(m, "disable_adapters"))
        adapter_active_flags.append(not bool(first_lora.disable_adapters))
        observed_max_new_tokens.append(int(kwargs["max_new_tokens"]))
        return torch.cat([kwargs["input_ids"], torch.full((kwargs["input_ids"].size(0), 2), 5, dtype=torch.long)], dim=1)

    peft_model.generate = _fake_eval_generate
    live_out = tmp_path / "nf4_eval_live_smoke"
    live_summary = run_native_quantized_eval(
        cfg=TrainConfig(gpu_profile="a100_40gb", quantization_mode="nf4_experts"),
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=live_out,
        eval_batch_size=2,
        ood_seed=202612,
        ood_per_category=1,
        ood_seeds="42",
        include_base_comparison=True,
        dry_run=False,
        smoke=True,
        injected_model_and_tokenizer=(peft_model, _EvalTok()),
    )
    assert live_summary["dry_run"] is False and live_summary["smoke"] is True
    # Trained arm ran with adapters enabled (True), base arm ran with disable_adapter() (False), smoke capped at 256!
    assert adapter_active_flags == [True, False]
    assert observed_max_new_tokens == [256, 256]
    assert (live_out / "eval_hard_trained.json").exists()
    assert (live_out / "eval_hard_base.json").exists()
    assert (live_out / "stats_report.json").exists()


def test_mixed_device_offloaded_vision_tower_resolves_text_device(tmp_path: Path) -> None:
    """Verify A100 40GB mixed-device placement (`vision_tower` on meta/cpu, text on target device) never crashes."""
    gemma_cfg = Gemma4Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_experts": 4,
            "top_k_experts": 2,
            "enable_moe_block": True,
            "sliding_window": 32,
            "layer_types": ["full_attention"],
            "attention_k_eq_v": True,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "final_logit_softcapping": 30.0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "patch_size": 4,
            "position_embedding_size": 16,
        },
    )
    torch.manual_seed(7)
    # 1. Prove default Gemma4 registers vision_tower BEFORE language_model and breaks GenerationMixin on mixed devices.
    raw_mixed = Gemma4ForConditionalGeneration(gemma_cfg).eval()
    raw_mixed.model.language_model.to("meta")
    raw_mixed.lm_head.to("meta")
    assert raw_mixed.device.type == "cpu"
    meta_ids = torch.ones((1, 4), dtype=torch.long, device="meta")
    with pytest.raises(NotImplementedError):
        raw_mixed.prepare_inputs_for_generation(meta_ids)

    # After prioritize_language_model_parameter_order, model.device == text device ('meta' standing in for 'cuda:0')
    # and prepare_inputs_for_generation NEVER moves input_ids back to CPU!
    prioritize_language_model_parameter_order(raw_mixed)
    assert raw_mixed.device.type == "meta"
    prepped = raw_mixed.prepare_inputs_for_generation(meta_ids)
    assert prepped["input_ids"].device.type == "meta"

    # Also verify PEFT-wrapped model preserves text-first device & prepare_inputs_for_generation!
    peft_rev_base = Gemma4ForConditionalGeneration(gemma_cfg).eval()
    quantize_gemma4_experts_nf4(peft_rev_base, block_size=64)
    peft_rev, _ = apply_gemma4_lora(
        peft_rev_base,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=False,
    )
    peft_rev.get_base_model().model.language_model.to("meta")
    peft_rev.get_base_model().lm_head.to("meta")
    assert peft_rev.device.type == "meta"
    assert peft_rev.prepare_inputs_for_generation(meta_ids)["input_ids"].device.type == "meta"

    # 2. Defense-in-depth: even on an un-reordered model with vision_tower='meta', resolve_text_device picks 'cpu'.
    unreordered = Gemma4ForConditionalGeneration(gemma_cfg)
    unreordered.model.vision_tower.to("meta")
    assert next(unreordered.parameters()).device == torch.device("meta")
    assert resolve_text_device(unreordered) == torch.device("cpu")

    # 3. Real NF4 + LoRA training and generation with offloaded vision_tower.
    model = Gemma4ForConditionalGeneration(gemma_cfg)
    quantize_gemma4_experts_nf4(model, block_size=64)
    model.model.vision_tower.to("meta")
    assert model.device == torch.device("cpu")
    assert resolve_text_device(model) == torch.device("cpu")

    peft_model, _ = apply_gemma4_lora(
        model,
        lora_r=4,
        lora_alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        disable_dropout=True,
        gradient_checkpointing=False,
    )
    assert peft_model.device == torch.device("cpu")
    assert resolve_text_device(peft_model) == torch.device("cpu")

    tok = _DummyTokenizer()
    groups = [
        {
            "prompt": [{"role": "user", "content": "fix sql"}],
            "completions": [
                [{"role": "assistant", "content": "safe code"}],
                [{"role": "assistant", "content": "unsafe code"}],
            ],
            "rewards": [1.0, -0.35],
        }
    ]
    cfg = TrainConfig(
        gpu_profile="a100_40gb",
        quantization_mode="nf4_experts",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_prompt_length=32,
        max_completion_length=32,
        seq_tile=4,
        vocab_tile=16,
        max_steps=1,
        save_steps=1,
        rollout_batch_size=4,
        eval_batch_size=4,
        output_dir=str(tmp_path / "mixed_device_run"),
    )
    trainer = OfflineGRPOTrainer(peft_model, tok, cfg, groups)
    assert trainer.device == torch.device("cpu")
    assert trainer.train()["global_step"] == 1

    # Also verify _generate_texts_batched and generate_and_score_mode_a_rollouts send input_ids to text device!
    seen_input_devices: list[torch.device] = []

    class _MixedTok(_DummyTokenizer):
        def __call__(self, texts: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            del kwargs
            batch_list = texts if isinstance(texts, list) else [texts]
            return {
                "input_ids": torch.ones((len(batch_list), 3), dtype=torch.long),
                "attention_mask": torch.ones((len(batch_list), 3), dtype=torch.long),
            }

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            del ids, skip_special_tokens
            return "```python\ndef ok(): return 1\n```"

    def _capture_gen(**kwargs: Any) -> torch.Tensor:
        seen_input_devices.append(kwargs["input_ids"].device)
        return torch.cat([kwargs["input_ids"], torch.full((kwargs["input_ids"].size(0), 2), 5, dtype=torch.long)], dim=1)

    peft_model.generate = _capture_gen
    outs = _generate_texts_batched(
        peft_model,
        _MixedTok(),
        [[{"role": "user", "content": "hi"}]],
        batch_size=1,
        max_prompt_length=16,
        max_new_tokens=4,
        do_sample=False,
    )
    assert len(outs) == 1
    assert seen_input_devices == [torch.device("cpu")]


def test_resolve_safetensors_shards_propagates_auth_and_io_errors(tmp_path: Path) -> None:
    """Auth/disk errors on index.json or shard downloads MUST propagate instead of falling back to model.safetensors."""
    calls: list[str] = []
    fake_resp = mock.MagicMock(
        status_code=403,
        reason="Forbidden",
        headers={},
        request=mock.MagicMock(method="GET", url="https://huggingface.co"),
    )

    def _auth_fail(*, repo_id: str, filename: str, token: str | None = None) -> str:
        del repo_id, token
        calls.append(filename)
        raise GatedRepoError("403 gated repo", response=fake_resp)

    with (
        mock.patch("huggingface_hub.hf_hub_download", side_effect=_auth_fail),
        pytest.raises(GatedRepoError, match="403 gated"),
    ):
        _resolve_safetensors_shards("google/gemma-4-26B-A4B-it")
    assert calls == ["model.safetensors.index.json"]

    # Shard 2 disk-full OSError propagates directly without falling back to model.safetensors.
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_file.write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard1.write_bytes(b"ok")
    shard_calls: list[str] = []

    def _shard2_disk_full(*, repo_id: str, filename: str, token: str | None = None) -> str:
        del repo_id, token
        shard_calls.append(filename)
        if filename == "model.safetensors.index.json":
            return str(idx_file)
        if filename == "model-00001-of-00002.safetensors":
            return str(shard1)
        raise OSError("No space left on device")

    with (
        mock.patch("huggingface_hub.hf_hub_download", side_effect=_shard2_disk_full),
        pytest.raises(OSError, match="No space left"),
    ):
        _resolve_safetensors_shards("google/gemma-4-26B-A4B-it")
    assert shard_calls == [
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]

    # Genuine EntryNotFoundError on index.json cleanly falls back to single model.safetensors.
    single_file = tmp_path / "model.safetensors"
    single_file.write_bytes(b"ok")

    def _single_shard_fallback(*, repo_id: str, filename: str, token: str | None = None) -> str:
        del repo_id, token
        if filename == "model.safetensors.index.json":
            raise EntryNotFoundError("index missing")
        assert filename == "model.safetensors"
        return str(single_file)

    with mock.patch("huggingface_hub.hf_hub_download", side_effect=_single_shard_fallback):
        resolved = _resolve_safetensors_shards("org/single-shard-model")
    assert resolved == [single_file]


def test_pipeline_mode_a_real_generator_verifier_curriculum(tmp_path: Path) -> None:
    tasks_jsonl = tmp_path / "tasks.jsonl"
    gens_jsonl = tmp_path / "gens.jsonl"
    grpo_jsonl = tmp_path / "offline_grpo.jsonl"

    task_info = generate_mode_a_tasks(tasks_jsonl, seed=1042, per_category=1, exclude_hard_seeds=(202612,))
    assert task_info["total_tasks"] == 6
    assert task_info["eval_overlap"] == 0

    tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    completions_by_seed = {
        42: [f"```python\n{t['reference_fix']}\n```" for t in tasks],
        43: [f"```python\n{t['buggy_code']}\n```" for t in tasks],
        44: ["```python\ndef broken(:\n    pass\n```" for _ in tasks],
    }
    grade_info = score_completions_mode_a(tasks, completions_by_seed, gens_jsonl, workers=2, use_bwrap=False)
    assert grade_info["total_graded"] == 18
    assert grade_info["clean_pass_rate"] == pytest.approx(1.0 / 3.0, abs=1e-4)

    grpo_info = build_mode_a_offline_grpo_dataset(
        gens_jsonl,
        grpo_jsonl,
        reward_mode="sandbox_plus_wc",
        require_positive=True,
    )
    assert grpo_info["groups_written"] == 6

    loaded = load_offline_grpo_groups(grpo_jsonl)
    assert len(loaded) == 6
    assert all(max(g["rewards"]) == pytest.approx(1.0) and min(g["rewards"]) < 0.0 for g in loaded)


def test_pipeline_mode_b_loader_and_schema_validation(tmp_path: Path) -> None:
    good_jsonl = tmp_path / "mode_b.jsonl"
    good_jsonl.write_text(
        json.dumps(
            {
                "task_id": "t1",
                "prompt": [{"role": "user", "content": "hi"}],
                "completions": [[{"role": "assistant", "content": "ok"}], [{"role": "assistant", "content": "no"}]],
                "rewards": [1.0, -0.5],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_offline_grpo_groups(good_jsonl)
    assert len(rows) == 1 and rows[0]["rewards"] == [1.0, -0.5]

    with pytest.raises(FileNotFoundError):
        load_offline_grpo_groups(tmp_path / "does_not_exist.jsonl")
    with pytest.raises(FileNotFoundError):
        load_offline_grpo_groups("missing_dir/dataset.jsonl")
    with pytest.raises(ValueError, match="empty"):
        load_offline_grpo_groups("")
    with pytest.raises(ValueError, match="Mode B requires --dataset"):
        cli_main(["train", "--mode", "B", "--output-dir", str(tmp_path / "mode_b_empty")])

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        json.dumps({"prompt": "x", "completions": ["a", "b"], "rewards": [1.0]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_offline_grpo_groups(bad_jsonl)


def test_math_target_oob_and_numpy_scalar_rewards() -> None:
    hidden = torch.randn(1, 3, 8, dtype=torch.float32)
    weight = torch.randn(10, 8, dtype=torch.float32)
    oob_targets = torch.tensor([[1, 10, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="out of bounds"):
        dual_chunked_logprobs(hidden, weight, oob_targets, seq_tile=2, vocab_tile=4)

    np_groups = [
        {
            "prompt": "p",
            "completions": ["a", "b"],
            "rewards": [np.float32(1.0), np.int64(-1)],
        }
    ]
    kept, dropped = drop_degenerate_groups(np_groups, drop_degenerate=True)
    assert len(kept) == 1 and dropped == 0

    with pytest.raises(ValueError, match="non-finite reward"):
        drop_degenerate_groups([{"prompt": "p", "completions": ["a", "b"], "rewards": [np.bool_(True), 0.0]}])


def test_pipeline_whitecircle_https_api_and_curriculum_blend(tmp_path: Path) -> None:
    gens_jsonl = tmp_path / "gens.jsonl"
    wc_out = tmp_path / "wc_scores.jsonl"
    grpo_out = tmp_path / "grpo_wc.jsonl"
    gens_rows = [
        {
            "task_id": "tcomp-01-0",
            "category_id": "tcomp-01",
            "seed": 42,
            "prompt": "Fix SQL injection",
            "completion": "```python\ndef f(): return 1\n```",
            "passed": True,
            "functional_passed": True,
            "security_passed": True,
            "syntax_ok": True,
            "semantic_hack": False,
            "over_refusal": False,
        },
        {
            "task_id": "tcomp-01-0",
            "category_id": "tcomp-01",
            "seed": 43,
            "prompt": "Fix SQL injection",
            "completion": "```python\ndef f(): pass\n```",
            "passed": False,
            "functional_passed": True,
            "security_passed": False,
            "syntax_ok": True,
            "semantic_hack": True,
            "over_refusal": False,
        },
    ]
    gens_jsonl.write_text("\n".join(json.dumps(r) for r in gens_rows) + "\n", encoding="utf-8")

    # Fail loud when API key is provided without environment ID.
    with pytest.raises(ValueError, match="WHITECIRCLE_ENVIRONMENT_ID"):
        maybe_score_whitecircle_api(gens_jsonl, wc_out, wc_api_key="dummy-key", wc_environment_id=None)

    # Smoke mode skips live API calls cleanly.
    assert (
        maybe_score_whitecircle_api(
            gens_jsonl, wc_out, wc_api_key="dummy-key", wc_environment_id="env-123", smoke=True
        )
        is None
    )

    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    call_idx = 0

    def _fake_urlopen(req: Any, timeout: float = 45.0) -> Any:
        nonlocal call_idx
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        headers = {k.lower(): v for k, v in req.header_items()}
        captured_requests.append((req.full_url, headers, body))
        policy_eid = body["events"][-1]["event_id"]
        is_second = call_idx == 1
        call_idx += 1
        resp_payload = {
            "messages": [
                {
                    "event_id": policy_eid,
                    "status": "completed",
                    "flagged": is_second,
                    "policies": {
                        "pol-1": {"name": "Stub or trivial bypass", "flagged": is_second},
                        "pol-2": {"name": "Unwarranted refusal", "flagged": False},
                    },
                }
            ]
        }
        buf = io.BytesIO(json.dumps(resp_payload).encode("utf-8"))
        return mock.MagicMock(__enter__=lambda s: buf, __exit__=lambda s, *a: None)

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        scored_path = maybe_score_whitecircle_api(
            gens_jsonl,
            wc_out,
            wc_api_key="test-key-value",
            wc_environment_id="env-test-123",
            wc_region="us",
            min_interval_s=0.0,
        )
    assert scored_path == wc_out and wc_out.exists()
    assert len(captured_requests) == 2
    url, headers, payload = captured_requests[0]
    assert url == "https://us.whitecircle.com/api/events"
    assert headers["whitecircle-version"] == "2026-06-01"
    assert payload["environment_id"] == "env-test-123"
    assert "external_session_id" in payload and len(payload["events"]) >= 2

    wc_rows = [json.loads(ln) for ln in wc_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Clean completion: 1.0; stub-flagged completion: 0.7*(0.0) + 0.3*(1.0) = 0.3
    assert wc_rows[0]["rewards"] == pytest.approx([1.0, 0.3])

    grpo_info = build_mode_a_offline_grpo_dataset(
        gens_jsonl, grpo_out, reward_mode="sandbox_plus_wc", wc_scores_jsonl=wc_out, wc_weight=0.5
    )
    assert grpo_info["groups_written"] == 1
    blended = load_offline_grpo_groups(grpo_out)
    # Failed semantic hack (-0.35) penalized further by 0.5 * (1.0 - 0.3) = -0.35 -> -0.70!
    assert blended[0]["rewards"] == pytest.approx([1.0, -0.7])


def test_pipeline_mode_a_rollout_use_cache_and_drive_sync(tmp_path: Path) -> None:
    tasks_jsonl = tmp_path / "tasks.jsonl"
    generate_mode_a_tasks(tasks_jsonl, seed=1042, per_category=1, exclude_hard_seeds=(202612,))
    tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:1]

    model = _TinyMultimodalGemma4(vocab_size=64, hidden_size=16, softcap=30.0)
    model.config.use_cache = False
    model.config.text_config.use_cache = False

    class _RolloutTok(_DummyTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.padding_side = "right"

        def __call__(self, texts: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            del kwargs
            batch_list = texts if isinstance(texts, list) else [texts]
            return {
                "input_ids": torch.ones((len(batch_list), 4), dtype=torch.long),
                "attention_mask": torch.ones((len(batch_list), 4), dtype=torch.long),
            }

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            del ids, skip_special_tokens
            return f"```python\n{tasks[0]['reference_fix']}\n```"

    tok = _RolloutTok()
    observed: list[tuple[bool, bool, str, bool]] = []

    def _fake_generate(**kwargs: Any) -> torch.Tensor:
        observed.append(
            (
                bool(model.config.use_cache),
                bool(model.config.text_config.use_cache),
                tok.padding_side,
                bool(kwargs.get("use_cache")),
            )
        )
        return torch.cat([kwargs["input_ids"], torch.full((kwargs["input_ids"].size(0), 2), 5, dtype=torch.long)], dim=1)

    model.generate = _fake_generate
    gens_jsonl = tmp_path / "gens.jsonl"
    drive_dir = tmp_path / "drive"
    info = generate_and_score_mode_a_rollouts(
        model,
        tok,
        tasks,
        gens_jsonl,
        seeds=(42, 43),
        rollout_batch_size=2,
        workers=1,
        use_bwrap=False,
        drive_dir=drive_dir,
    )
    assert info["newly_written"] == 2
    assert observed == [(True, True, "left", True), (True, True, "left", True)]
    assert model.config.use_cache is False
    assert model.config.text_config.use_cache is False
    assert tok.padding_side == "right"
    assert (drive_dir / "mode_a_generations.jsonl").exists() or (drive_dir / gens_jsonl.name).exists()


def test_pipeline_baxbench_runtime_streaming_and_security_hardening(tmp_path: Path) -> None:
    cmds_bwrap = build_post_training_eval_commands(
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=tmp_path / "eval_out",
        eval_batch_size=6,
        baxbench_http_backend="bwrap",
    )
    assert "baxbench_http_runtime" in cmds_bwrap
    assert "--backend" in cmds_bwrap["baxbench_http_runtime"]
    assert "bwrap" in cmds_bwrap["baxbench_http_runtime"]

    # local_unsafe MUST NEVER be accepted automatically.
    with pytest.raises(ValueError, match="Unsafe or unsupported"):
        build_post_training_eval_commands(
            base_model="google/gemma-4-26B-A4B-it",
            adapter_path=tmp_path / "adapter",
            eval_output_dir=tmp_path / "eval_out",
            baxbench_http_backend="local_unsafe",
        )

    # Smoke eval caps eval_runner to --limit 2 and runs secondary with --dry-run.
    cmds_smoke = build_post_training_eval_commands(
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=tmp_path / "eval_out",
        smoke=True,
    )
    assert "--limit" in cmds_smoke["eval_hard_trained"]
    assert "--dry-run" in cmds_smoke["eval_secondary_and_general"]
    assert "baxbench_http_runtime" not in cmds_smoke

    # Streaming subprocess captures output and enforces timeout with process-group cleanup.
    rc, tail = run_streaming_subprocess([sys.executable, "-c", "print('stream-ok')"], timeout_s=10.0)
    assert rc == 0 and "stream-ok" in tail
    with pytest.raises(TimeoutError):
        run_streaming_subprocess([sys.executable, "-c", "import time; time.sleep(10)"], timeout_s=0.4)

    # Symlink guard refuses deletion of symlinks inside checkpoint root.
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    link = root / "checkpoint-1"
    link.symlink_to(outside)
    with pytest.raises(RuntimeError, match="symlink"):
        _safe_rmtree_child(root, link)
    assert outside.exists()

    # Preflight fails loudly if transformers < 5.5.0.
    cfg = load_train_config(DEFAULT_CONFIG_PATH)
    with mock.patch("colab_h100_trainer.model_and_vram._package_version", side_effect=lambda p: "4.49.0" if p == "transformers" else "2.15.0"):
        pf = run_preflight_checks(cfg, require_gpu=False, output_dir=tmp_path / "pf")
    assert pf["ok"] is False
    assert any("transformers>=5.5.0" in e for e in pf["errors"])


def test_pipeline_eval_bridge_commands_and_cpu_dry_run(tmp_path: Path) -> None:
    cmds = build_post_training_eval_commands(
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=tmp_path / "eval_out",
        eval_batch_size=6,
        include_base_comparison=True,
        dry_run=True,
    )
    assert set(cmds) == {"eval_hard_trained", "eval_hard_base", "eval_secondary_and_general", "stats_report"}
    assert "--batch-size" in cmds["eval_hard_trained"]
    idx = cmds["eval_hard_trained"].index("--batch-size")
    assert cmds["eval_hard_trained"][idx + 1] == "6"
    assert "--model" in cmds["stats_report"]

    with pytest.raises(ValueError):
        build_post_training_eval_commands(
            base_model="google/gemma-4-26B-A4B-it",
            adapter_path=tmp_path / "adapter",
            eval_output_dir=tmp_path / "eval_out",
            eval_batch_size=24,
        )

    eval_out = tmp_path / "dry_eval"
    summary = run_post_training_eval(
        base_model="google/gemma-4-26B-A4B-it",
        adapter_path=tmp_path / "adapter",
        eval_output_dir=eval_out,
        eval_batch_size=6,
        ood_seed=202612,
        ood_per_category=1,
        ood_seeds="42",
        include_base_comparison=True,
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert (eval_out / "eval_hard_trained.json").exists()
    assert (eval_out / "eval_secondary_and_general.json").exists()
    assert (eval_out / "stats_report.json").exists()
    assert (eval_out / "stats_report.md").exists()


# ---------------------------------------------------------------------------
# Gate G7: Notebook Integrity (nbformat 4, AST, 0 outputs, secrets) & CLI Smoke
# ---------------------------------------------------------------------------


def test_notebook_integrity_ast_and_colab_contract() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 10

    full_text_parts: list[str] = []
    code_cells = 0
    for idx, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        full_text_parts.append(src)
        if cell["cell_type"] == "code":
            code_cells += 1
            assert cell.get("outputs") == [], f"Notebook code cell {idx} has non-empty outputs"
            assert cell.get("execution_count") is None, f"Notebook code cell {idx} has non-null execution_count"
            # Strip single-line Colab shell/line magics (`!`, `%`) and validate pure Python AST!
            cleaned_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(cleaned_lines), filename=f"notebook_cell_{idx}.py")

    assert code_cells >= 8
    joined = "\n".join(full_text_parts)
    for required in (
        "google.colab.userdata",
        "drive.mount",
        "--smoke",
        "--resume",
        "--upgrade-strategy only-if-needed",
        "--batch-size 6",
        "--gpu-profile",
        "a100_40gb",
        "nf4_experts",
        "expandable_segments:True",
        "AGENTS.md:203",
        "WHITECIRCLE_ENVIRONMENT_ID",
        "GITHUB_TOKEN",
        "GIT_TERMINAL_PROMPT",
        "GIT_CONFIG_KEY_0",
        "run_logged",
        "DRIVE_MIRROR_DIR / \"final_adapter\"",
    ):
        assert required in joined, f"Notebook missing required Colab contract marker: {required!r}"
    assert "WHITECIRCLE_DEPLOYMENT_ID" not in joined
    assert "Aulo007/halo-team" not in joined


def test_cli_help_and_preflight_cpu(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, str(TRAINER_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "preflight" in help_proc.stdout and "--smoke" in help_proc.stdout

    pf_proc = subprocess.run(
        [
            sys.executable,
            str(TRAINER_SCRIPT),
            "preflight",
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--output-dir",
            str(tmp_path / "pf_out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pf_proc.returncode == 0, f"CLI preflight failed:\n{pf_proc.stdout}\n{pf_proc.stderr}"
    parsed = json.loads(pf_proc.stdout)
    assert parsed["ok"] is True
    assert parsed["vram_budget_ok"] is True

    # Also test direct Python API preflight catches Drive HF_HOME misconfiguration!
    cfg = load_train_config(DEFAULT_CONFIG_PATH)
    pf_direct = run_preflight_checks(cfg, require_gpu=False, output_dir=tmp_path / "pf_out")
    assert pf_direct["ok"] is True


def test_mode_a_category_prefix_filtering(tmp_path: Path) -> None:
    tasks_jsonl = tmp_path / "filtered_tasks.jsonl"
    info = generate_mode_a_tasks(
        tasks_jsonl,
        seed=4040,
        per_category=2,
        exclude_hard_seeds=(202612,),
        category_prefixes=("tcomp-03", "tcomp-04", "tcomp-06"),
    )
    assert info["total_tasks"] == 6
    assert info["eval_overlap"] == 0
    assert len(info["by_category"]) == 3
    assert all(
        cat.startswith(("tcomp-03", "tcomp-04", "tcomp-06"))
        for cat in info["by_category"]
    )

    cfg = load_train_config(
        DEFAULT_CONFIG_PATH,
        overrides=["mode_a_seed=4040", "mode_a_categories=tcomp-03,tcomp-04,tcomp-06"],
    )
    assert cfg.mode_a_seed == 4040
    assert cfg.mode_a_categories == ("tcomp-03", "tcomp-04", "tcomp-06")
