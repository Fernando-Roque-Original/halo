"""Pure-PyTorch 4-bit NF4 quantization for Gemma 4 3D MoE experts (`Gemma4TextExperts`).

Why this exists:
- `Gemma4TextExperts` stores all 22.84B routed MoE expert weights as fused 3D `nn.Parameter`s
  (`gate_up_proj [128, 1408, 2816]` and `down_proj [128, 2816, 704]`), which stock
  `BitsAndBytesConfig(load_in_4bit=True)` completely skips (leaving 42.54 GiB bf16 -> OOM on A100 40GB).
- `moe_intermediate_size=704` is divisible by `64` (11 * 64), NOT `128`, so `block_size=64` is required.
- Quantizing ONLY the frozen 3D routed experts to 4-bit NF4 (`0.53125 B/param`, 3.76x compression:
  42.54 GiB -> 11.30 GiB) keeps ALL attention (`q,k,v,o_proj`), router, dense MLP, norms, and tied
  `embed_tokens`/`lm_head` in 100% pure bf16 (~4.47 GiB) — preserving Gemma 4's sensitive router
  margins, exact `dual_chunked_logprobs` softcapping, standard PEFT LoRA `disable_adapter()` ref
  passes, and `merge_and_unload()` portability onto bf16 H100/H200/Halo!
- Streaming safetensors meta-init loader materializes weights directly from shards into NF4 buffers
  one tensor at a time (< 4 GiB CPU RAM, ~16-17 GiB GPU VRAM peak on A100 40GB).
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

# Exact Dettmers (QLoRA) 16-level NormalFloat4 codebook.
NF4_CODEBOOK_VALUES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

NON_TEXT_PREFIX_TOKENS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "audio_tower",
    "audio_model",
    "multi_modal_projector",
    "mm_projector",
    "embed_vision",
    "embed_audio",
)


def _nf4_codebook(device: torch.device) -> torch.Tensor:
    return torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32, device=device)


def _nf4_thresholds(codebook: torch.Tensor) -> torch.Tensor:
    return 0.5 * (codebook[:-1] + codebook[1:])


def pack_nf4_3d(
    weight: torch.Tensor,
    *,
    block_size: int = 64,
    expert_chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 3D `[E, O, I]` expert tensor into 4-bit NF4 `(packed_uint8 [E, O, I//2], scales_bf16 [E, O, I//B])`."""
    if weight.dim() != 3:
        raise ValueError(f"pack_nf4_3d expects a 3D [E, O, I] tensor, got shape {tuple(weight.shape)}")
    if block_size < 2 or block_size % 2 != 0:
        raise ValueError(f"block_size must be an even integer >= 2, got {block_size}")
    num_experts, out_dim, in_dim = weight.shape
    if in_dim % block_size != 0:
        raise ValueError(
            f"Expert input dim {in_dim} is not divisible by block_size={block_size} "
            "(for Gemma 4 moe_intermediate_size=704, use block_size=64)."
        )

    device = weight.device
    codebook = _nf4_codebook(device)
    thresholds = _nf4_thresholds(codebook)
    num_blocks = in_dim // block_size

    packed = torch.empty((num_experts, out_dim, in_dim // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((num_experts, out_dim, num_blocks), dtype=torch.bfloat16, device=device)

    chunk = max(1, int(expert_chunk_size))
    with torch.no_grad():
        for start in range(0, num_experts, chunk):
            end = min(start + chunk, num_experts)
            w_chunk = weight[start:end].float().reshape(end - start, out_dim, num_blocks, block_size)
            absmax = w_chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            normed = (w_chunk / absmax).clamp(-1.0, 1.0)
            q = torch.bucketize(normed, thresholds).to(torch.uint8)
            q_pairs = q.reshape(end - start, out_dim, in_dim // 2, 2)
            packed[start:end] = (q_pairs[..., 0] << 4) | q_pairs[..., 1]
            scales[start:end] = absmax.squeeze(-1).to(torch.bfloat16)

    return packed, scales


def dequantize_nf4_2d(
    packed_2d: torch.Tensor,
    scales_2d: torch.Tensor,
    codebook: torch.Tensor,
    *,
    block_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize one 2D expert matrix `[O, I//2]` uint8 + `[O, I//B]` bf16 scales -> `[O, I]`."""
    out_dim, half_in = packed_2d.shape
    in_dim = half_in * 2
    num_blocks = in_dim // block_size

    hi = (packed_2d >> 4).to(torch.long)
    lo = (packed_2d & 0x0F).to(torch.long)
    indices = torch.stack((hi, lo), dim=-1).reshape(out_dim, num_blocks, block_size)
    dequant = codebook[indices] * scales_2d.float().unsqueeze(-1)
    return dequant.reshape(out_dim, in_dim).to(out_dtype)


class _FrozenNF4LinearFn(torch.autograd.Function):
    """Differentiable linear op `x @ W^T` against a frozen 4-bit NF4 expert weight.

    Dequantizes a single active expert on-the-fly in forward and recomputes it in backward
    without saving the bf16 matrix or `x` (frozen weights need no `grad_weight`).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        packed_2d: torch.Tensor,
        scales_2d: torch.Tensor,
        codebook: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        w = dequantize_nf4_2d(packed_2d, scales_2d, codebook, block_size=block_size, out_dtype=x.dtype)
        out = F.linear(x, w)
        ctx.save_for_backward(packed_2d, scales_2d, codebook)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if not ctx.needs_input_grad[0]:
            return (None, None, None, None, None)
        packed_2d, scales_2d, codebook = ctx.saved_tensors
        w = dequantize_nf4_2d(packed_2d, scales_2d, codebook, block_size=ctx.block_size, out_dtype=grad_out.dtype)
        grad_x = torch.matmul(grad_out, w)
        return (grad_x, None, None, None, None)


class QuantizedNF4Gemma4Experts(nn.Module):
    """Drop-in 4-bit NF4 replacement for `Gemma4TextExperts` (3.76x VRAM reduction, frozen experts)."""

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        block_size: int = 64,
        gate_up_packed: torch.Tensor | None = None,
        gate_up_scales: torch.Tensor | None = None,
        down_packed: torch.Tensor | None = None,
        down_scales: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.block_size = int(block_size)

        target_dev = torch.device(device) if device is not None else (
            gate_up_packed.device if gate_up_packed is not None else torch.device("cpu")
        )
        self.register_buffer("nf4_codebook", _nf4_codebook(target_dev), persistent=False)

        if gate_up_packed is None:
            gate_up_packed = torch.empty(
                (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2),
                dtype=torch.uint8,
                device="meta",
            )
            gate_up_scales = torch.empty(
                (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // self.block_size),
                dtype=torch.bfloat16,
                device="meta",
            )
        if down_packed is None:
            down_packed = torch.empty(
                (self.num_experts, self.hidden_dim, self.intermediate_dim // 2),
                dtype=torch.uint8,
                device="meta",
            )
            down_scales = torch.empty(
                (self.num_experts, self.hidden_dim, self.intermediate_dim // self.block_size),
                dtype=torch.bfloat16,
                device="meta",
            )

        assert gate_up_scales is not None and down_scales is not None
        self.register_buffer("gate_up_packed", gate_up_packed, persistent=True)
        self.register_buffer("gate_up_scales", gate_up_scales, persistent=True)
        self.register_buffer("down_packed", down_packed, persistent=True)
        self.register_buffer("down_scales", down_scales, persistent=True)

    @classmethod
    def from_experts_module(cls, experts_module: nn.Module, *, block_size: int = 64) -> QuantizedNF4Gemma4Experts:
        """Convert an in-memory `Gemma4TextExperts` module to 4-bit NF4 in place."""
        gate_up = experts_module.gate_up_proj
        down = experts_module.down_proj
        if not isinstance(gate_up, torch.Tensor) or not isinstance(down, torch.Tensor):
            raise TypeError(f"Expected 3D expert tensor weights on {type(experts_module).__name__}")
        num_experts, two_inter, hidden_dim = gate_up.shape
        intermediate_dim = two_inter // 2

        if gate_up.is_meta or down.is_meta:
            return cls(
                num_experts=num_experts,
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                act_fn=experts_module.act_fn,
                block_size=block_size,
                device=torch.device("cpu"),
            )

        gu_packed, gu_scales = pack_nf4_3d(gate_up.detach(), block_size=block_size)
        d_packed, d_scales = pack_nf4_3d(down.detach(), block_size=block_size)
        return cls(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            act_fn=experts_module.act_fn,
            block_size=block_size,
            gate_up_packed=gu_packed,
            gate_up_scales=gu_scales,
            down_packed=d_packed,
            down_scales=d_scales,
            device=gu_packed.device,
        )

    def load_expert_tensor(self, proj_name: str, tensor: torch.Tensor, *, target_device: torch.device) -> None:
        """Pack one streamed 3D expert weight tensor directly onto `target_device` and drop bf16 source."""
        packed, scales = pack_nf4_3d(tensor.to(device=target_device), block_size=self.block_size)
        if self.nf4_codebook.device != target_device:
            self.register_buffer("nf4_codebook", _nf4_codebook(target_device), persistent=False)
        if proj_name == "gate_up_proj":
            self.register_buffer("gate_up_packed", packed, persistent=True)
            self.register_buffer("gate_up_scales", scales, persistent=True)
        elif proj_name == "down_proj":
            self.register_buffer("down_packed", packed, persistent=True)
            self.register_buffer("down_scales", scales, persistent=True)
        else:
            raise ValueError(f"Unknown expert projection name: {proj_name!r}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `Gemma4TextExperts.forward` contract using single-expert NF4 dequantization."""
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        codebook = self.nf4_codebook
        if codebook.device != hidden_states.device:
            codebook = codebook.to(hidden_states.device)

        for expert_idx in expert_hit.squeeze(-1).tolist():
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up_out = _FrozenNF4LinearFn.apply(
                current_state,
                self.gate_up_packed[expert_idx],
                self.gate_up_scales[expert_idx],
                codebook,
                self.block_size,
            )
            gate, up = gate_up_out.chunk(2, dim=-1)
            activated = self.act_fn(gate) * up
            expert_out = _FrozenNF4LinearFn.apply(
                activated,
                self.down_packed[expert_idx],
                self.down_scales[expert_idx],
                codebook,
                self.block_size,
            )
            weighted = expert_out * top_k_weights[token_idx, top_k_pos, None].to(expert_out.dtype)
            final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

        return final_hidden_states


def _is_gemma4_experts_module(module: nn.Module) -> bool:
    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    return (
        isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
        and gate_up.dim() == 3
        and down.dim() == 3
        and hasattr(module, "act_fn")
    )


def prioritize_language_model_parameter_order(model: nn.Module) -> None:
    """Move non-text towers after `language_model` in `_modules` so `model.device` matches text device.

    In `transformers`, `Gemma4Model.__init__` registers `vision_tower` before `language_model`, and
    `PreTrainedModel.device` reads `next(iter(self.parameters())).device`. When `vision_tower` is
    offloaded to CPU on A100 40GB, `GenerationMixin.prepare_inputs_for_generation` would otherwise
    see `self.device == cpu != meta` and move `input_ids` from `cuda:0` back to `cpu` before `forward()`.
    Plain dict pop/re-insert preserves all parameter names and `state_dict()` keys with zero hooks.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") and callable(model.get_base_model) else model
    inner = getattr(base, "model", base)
    mods = getattr(inner, "_modules", None)
    if not isinstance(mods, dict) or "language_model" not in mods:
        return
    for tower_key in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
        if tower_key in mods:
            mods[tower_key] = mods.pop(tower_key)


def quantize_gemma4_experts_nf4(model: nn.Module, *, block_size: int = 64) -> int:
    """Replace every 3D `Gemma4TextExperts` module in `model` with `QuantizedNF4Gemma4Experts` in place."""
    targets: list[tuple[str, nn.Module]] = [
        (name, mod) for name, mod in model.named_modules() if name and _is_gemma4_experts_module(mod)
    ]
    for name, mod in targets:
        parent_path, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        quantized = QuantizedNF4Gemma4Experts.from_experts_module(mod, block_size=block_size)
        setattr(parent, child_name, quantized)
    prioritize_language_model_parameter_order(model)
    if targets:
        logger.info("Quantized %d Gemma 4 3D MoE expert modules to 4-bit NF4 (block_size=%d).", len(targets), block_size)
    return len(targets)


def _entry_not_found_error_cls() -> type[BaseException]:
    hf_utils = importlib.import_module("huggingface_hub.utils")
    cls = getattr(hf_utils, "EntryNotFoundError", None)
    if cls is None:
        hf_errors = importlib.import_module("huggingface_hub.errors")
        cls = hf_errors.EntryNotFoundError
    return cls


def _is_non_text_key(key: str) -> bool:
    parts = key.split(".")
    return any(tok in parts or tok in key for tok in NON_TEXT_PREFIX_TOKENS)


def _resolve_safetensors_shards(model_id_or_path: str | Path, *, token: str | None = None) -> list[Path]:
    local_dir = Path(model_id_or_path)
    if local_dir.is_dir():
        index_file = local_dir / "model.safetensors.index.json"
        if index_file.is_file():
            weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(weight_map.values()))
            return [local_dir / name for name in shard_names]
        single = local_dir / "model.safetensors"
        if single.is_file():
            return [single]
        shards = sorted(local_dir.glob("*.safetensors"))
        if shards:
            return shards
        raise FileNotFoundError(f"No safetensors files found in local model dir: {local_dir}")

    hf_hub = importlib.import_module("huggingface_hub")
    entry_not_found_cls = _entry_not_found_error_cls()

    repo_id = str(model_id_or_path)
    try:
        index_path = Path(hf_hub.hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", token=token))
    except entry_not_found_cls:
        single_path = Path(hf_hub.hf_hub_download(repo_id=repo_id, filename="model.safetensors", token=token))
        return [single_path]

    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    return [
        Path(hf_hub.hf_hub_download(repo_id=repo_id, filename=shard_name, token=token))
        for shard_name in shard_names
    ]


def _set_module_tensor(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    parent_path, _, attr = key.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    if attr in parent._parameters:
        existing = parent._parameters[attr]
        req_grad = False if existing is None else bool(existing.requires_grad)
        parent._parameters[attr] = nn.Parameter(tensor, requires_grad=req_grad)
    elif attr in parent._buffers:
        parent._buffers[attr] = tensor
    else:
        raise KeyError(f"Checkpoint key {key!r} does not match a parameter or buffer on {type(parent).__name__}")


def _materialize_non_persistent_buffers(
    model: nn.Module,
    *,
    text_device: torch.device,
    offload_vision_to_cpu: bool,
) -> None:
    """Recompute all meta-dropped non-persistent buffers (`embed_scale`, text RoPE, vision RoPE)."""
    for name, module in model.named_modules():
        dev = torch.device("cpu") if (offload_vision_to_cpu and _is_non_text_key(name)) else text_device
        if hasattr(module, "scalar_embed_scale") and "embed_scale" in module._buffers:
            module._buffers["embed_scale"] = torch.tensor(
                float(module.scalar_embed_scale), dtype=torch.float32, device=dev
            )
            continue

        if hasattr(module, "rope_init_fns") and hasattr(module, "layer_types"):
            cfg = module.config
            for layer_type in module.layer_types:
                if layer_type not in module.rope_init_fns:
                    continue
                rope_fn = module.rope_init_fns[layer_type]
                rope_cfg = cfg.per_layer_config[layer_type] if hasattr(cfg, "per_layer_config") else cfg
                inv_freq, attn_scale = rope_fn(rope_cfg, layer_type=layer_type)
                module._buffers[f"{layer_type}_inv_freq"] = inv_freq.to(device=dev, dtype=torch.float32)
                module._buffers[f"{layer_type}_original_inv_freq"] = inv_freq.clone().to(
                    device=dev, dtype=torch.float32
                )
                setattr(module, f"{layer_type}_attention_scaling", attn_scale)
            continue

        has_meta_buf = any(b is not None and b.is_meta for b in module._buffers.values())
        if has_meta_buf and hasattr(module, "config"):
            fresh = type(module)(module.config)
            for b_name, b_val in fresh._buffers.items():
                if b_val is not None:
                    module._buffers[b_name] = b_val.to(device=dev)


def load_gemma4_streaming_nf4_experts(
    model_id_or_path: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    block_size: int = 64,
    offload_vision_to_cpu: bool = True,
    attn_implementation: str = "sdpa",
    token: str | None = None,
) -> nn.Module:
    """Zero-OOM streaming safetensors meta-init loader for A100 40GB (`< 4 GiB` CPU RAM, `~16-17 GiB` VRAM)."""
    transformers = importlib.import_module("transformers")
    safetensors = importlib.import_module("safetensors")

    target_device = torch.device(device)
    shards = _resolve_safetensors_shards(model_id_or_path, token=token)
    config = transformers.AutoConfig.from_pretrained(str(model_id_or_path), token=token)

    with torch.device("meta"):
        try:
            model = transformers.AutoModelForImageTextToText.from_config(
                config, attn_implementation=attn_implementation
            )
        except Exception:
            model = transformers.AutoModelForCausalLM.from_config(
                config, attn_implementation=attn_implementation
            )

    quantize_gemma4_experts_nf4(model, block_size=block_size)

    loaded_keys: set[str] = set()
    expert_tensors_quantized = 0
    for shard_path in shards:
        with safetensors.safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            shard_keys = list(sf.keys())
            for key in shard_keys:
                tensor = sf.get_tensor(key)
                if key.endswith(".experts.gate_up_proj") or key.endswith(".experts.down_proj"):
                    parent_path, _, proj_name = key.rpartition(".")
                    expert_mod = model.get_submodule(parent_path)
                    if not isinstance(expert_mod, QuantizedNF4Gemma4Experts):
                        raise TypeError(
                            f"Expected QuantizedNF4Gemma4Experts at {parent_path!r}, got {type(expert_mod).__name__}"
                        )
                    expert_mod.load_expert_tensor(proj_name, tensor, target_device=target_device)
                    expert_tensors_quantized += 1
                    loaded_keys.add(key)
                    del tensor
                    continue

                if offload_vision_to_cpu and _is_non_text_key(key):
                    placed = tensor.to(device="cpu", dtype=dtype) if tensor.is_floating_point() else tensor.to("cpu")
                else:
                    placed = (
                        tensor.to(device=target_device, dtype=dtype)
                        if tensor.is_floating_point()
                        else tensor.to(device=target_device)
                    )
                _set_module_tensor(model, key, placed)
                loaded_keys.add(key)
                del tensor

    _materialize_non_persistent_buffers(
        model,
        text_device=target_device,
        offload_vision_to_cpu=offload_vision_to_cpu,
    )
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if out_emb is not None and in_emb is not None and out_emb.weight.is_meta and not in_emb.weight.is_meta:
        out_emb.weight = in_emb.weight

    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(
            f"Streaming NF4 loader left uninitialized meta tensors: params={meta_params[:5]}, buffers={meta_bufs[:5]}"
        )

    prioritize_language_model_parameter_order(model)

    # Preserve repo generation_config.json (e.g., Gemma 4 multi-EOS `[1, 106]`) that `from_config` omits.
    gen_cfg_cls = getattr(transformers, "GenerationConfig", None)
    if gen_cfg_cls is not None:
        with contextlib.suppress(OSError, ValueError, _entry_not_found_error_cls()):
            model.generation_config = gen_cfg_cls.from_pretrained(str(model_id_or_path), token=token)

    logger.info(
        "Streaming NF4 load complete from %d shard(s): %d tensors loaded (%d 3D expert tensors packed to NF4).",
        len(shards),
        len(loaded_keys),
        expert_tensors_quantized,
    )
    return model


def module_tensor_bytes(module: nn.Module) -> int:
    """Count total bytes across all parameters and persistent buffers in `module`."""
    tensors: Iterable[torch.Tensor] = (*module.parameters(), *module.buffers())
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t.is_meta:
            continue
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total
