# Google Colab Single-GPU (A100 40GB / A100 80GB / H100 80GB) Offline GRPO Trainer for `google/gemma-4-26B-A4B-it`

Turnkey, crash-proof **Google Colab A100 (40GB or 80GB) & H100 (80GB)** companion training and evaluation package for `gemma4_honest_coder` with exact **Halo 1.3.0 `grpo/offline`** mathematical parity and automatic single-GPU hardware detection (`gpu_profile: auto`).

> **Competition Rule Notice (`AGENTS.md:203`):**
> This package is a **Google Colab companion / rapid-iteration & reproduction trainer** designed for fast experimentation, on-policy data generation, and exact mathematical reproduction on a single Colab GPU (**A100 40GB**, **A100 80GB**, or **H100 80GB**) without Docker or multi-GPU cluster setup. It exports Halo-compatible Offline GRPO JSONL datasets and standard BF16 PEFT LoRA adapters (`q,k,v,o_proj`) that interoperate directly with `projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v1.yaml` and Halo cluster runs. **A Colab-only run does NOT replace the required Halo run for final competition judging.**

---

## 1. Multi-GPU Auto-Detection & Exact VRAM Budgets

`google/gemma-4-26B-A4B-it` stores all **22.84B** routed MoE expert weights as fused 3D `nn.Parameter` tensors (`gate_up_proj [128, 1408, 2816]`, `down_proj [128, 2816, 704]`), which stock `BitsAndBytesConfig(load_in_4bit=True)` completely skips (causing guaranteed OOM on A100 40GB).

On **A100 40GB**, our pure-PyTorch `nf4_experts` engine streams shards directly from safetensors into 4-bit NF4 (`block_size=64`, matching `moe_intermediate_size=704 = 11 * 64`) for **ONLY** the frozen 3D MoE experts (**3.76× compression**: `42.54 GiB -> 11.30 GiB`) while keeping **100% of attention (`q,k,v,o_proj`), router, dense MLP, norms, and tied `embed_tokens`/`lm_head` in pure BF16** (`4.47 GiB`) and offloading the unused vision tower to CPU (`< 4 GiB` load CPU RAM, `~15.8 GiB` GPU weights):

| Profile (`gpu_profile`) | Auto Detection | Mode | Usable / Ceiling | GPU Weights | Train Peak (`B=1, ga=8`) | Seq Defaults (Hard Cap) | Rollout / Eval (`bs`) |
|---|---|---|---:|---:|---:|---|---:|
| **`a100_40gb`** | `36 <= VRAM < 70 GiB` | `nf4_experts` (`block_size=64`, BF16 attn/router/head, vision CPU) | `39.6` / **`35.0 GiB`** | **15.8 GiB** | **~24.5 GiB** (`S=3584`) / **~26.0 GiB** (`S=4608`) | `2048 + 1536` (cap `2560+2048=4608`) | **~21.7 GiB** (`bs=4`, max `4`, native NF4 eval) |
| **`a100_80gb`** | `VRAM >= 70 GiB`, SM `< 9.0` | `bf16` (1 copy) | `79.2` / **`73.5 GiB`** | **48.1 GiB** | **~58.2 GiB** (`S=4608`) | `2560 + 2048` (cap `3072+2560<=5120`) | **~55.3 GiB** (`bs=6`, max `8`) |
| **`h100_80gb`** | `VRAM >= 70 GiB`, SM `>= 9.0` | `bf16` (1 copy) | `79.6` / **`74.0 GiB`** | **48.1 GiB** | **~58.2 GiB** (`S=4608`) | `2560 + 2048` (cap `3072+2560<=5120`) | **~55.3 GiB** (`bs=6`, max `8`) |
| **L4 / T4 (`< 36 GiB`)** | `< 36 GiB` | Rejected loudly in `preflight --require-gpu` | — | — | — | Requires `>= 36 GiB` VRAM | — |

**Google Drive Safety:** Keep `HF_HOME=/root/.cache/huggingface` on Colab's local SSD. Drive mirrors ONLY compact LoRA adapters (~96 MB), lightweight LoRA-only `trainer_state.pt` (~200 MB, `keep_last_n=2`), per-seed rollouts, and JSON/MD reports (< 1 GB total).

---

## 2. Package Architecture

All files live strictly inside `projects/gemma4_honest_coder/colab_h100_trainer/` (zero edits to any upstream Halo or team file):

| File | Responsibility |
|---|---|
| `grpo_math.py` | Pure-math Halo 1.3.0 Offline GRPO engine: `minmax` + `best_completion_emphasis=1.5`, scheduled dual negative-advantage clamp (`-0.5 -> -3.0`), `prob_weighted`/`reinforce` PG, Schulman `k3` KL (`KL_LOGRATIO_CLAMP=5.0`, detached policy ceiling), step-wide DAPO denominator, sync-free dual-chunked fp32 logprobs with Gemma 4 `final_logit_softcapping=30.0`, prefix-split chat tokenization, left/right padding collator. |
| `nf4_experts.py` | Pure-PyTorch 4-bit NF4 quantization (`block_size=64`) for Gemma 4 3D `Gemma4TextExperts` (`pack_nf4_3d`, `dequantize_nf4_2d`, `_FrozenNF4LinearFn`, `QuantizedNF4Gemma4Experts`) + zero-OOM streaming safetensors meta-init loader (`load_gemma4_streaming_nf4_experts`) with non-persistent buffer repair (`embed_scale`, RoPE `inv_freq`). |
| `model_and_vram.py` | Multi-GPU profile auto-detection (`a100_40gb`, `a100_80gb`, `h100_80gb`), profile-aware VRAM estimator & hard OOM guard, `patch_sdpa_for_wide_heads()` (Ampere SM80 & Hopper SM90), dynamic `resolve_gemma4_lora_exclusions()` (excludes vision/audio/media towers & `Gemma4ClippableLinear`), and `run_preflight_checks()`. |
| `pipelines.py` | Mode A (`tcomp-01..06` + 0-overlap guard vs `hard` + resumable rollouts w/ per-seed Drive sync + `verifier.py` + optional White Circle HTTPS `POST /api/events` blend + `curriculum_filter.py`), Mode B (local JSONL/JSON & HF Hub loader), `CheckpointSyncManager` (atomic backup-swap save/mirror, `final_adapter` Drive mirror, `--resume auto` restoring `train_metrics.jsonl`, private HF push), streaming subprocess runner, and OOD eval bridge (subprocess `eval_runner.py` / `eval_secondary_and_general.py` on 80GB; `run_native_quantized_eval` on A100 40GB using the same graders & schemas; isolated `baxbench_runtime` & `stats_report.py`). |
| `colab_h100_trainer.py` | Dependency-injectable `OfflineGRPOTrainer` + CLI (`preflight`, `prepare-data`, `train`, `eval`, `run-all`, `--gpu-profile`, `--quantization`, `--smoke`, `--resume auto`). |
| `colab_h100_config.yaml` | Production single-GPU default config matching `configs/offline_grpo_sandbox_wc_v1.yaml` with `gpu_profile: auto`. |
| `colab_h100_gemma4_offline_grpo.ipynb` | Turnkey Google Colab A100/H100 notebook (PT-BR/EN headers, Colab Secrets, private repo safe checkout, Drive mount, safe pip install, `--smoke` check, auto-resuming train, OOD eval, private HF upload). |
| `test_colab_h100_trainer.py` | Comprehensive CPU pytest suite covering math parity, softcap autograd gradcheck, NF4 3D expert quantization & streaming meta-init on real `Gemma4ForConditionalGeneration`, multi-GPU VRAM guards, native quantized eval, Mode A/B pipelines, and notebook/hygiene validation. |

---

## 3. Quickstart on Google Colab (A100 40GB / A100 80GB / H100 80GB)

1. Open `colab_h100_gemma4_offline_grpo.ipynb` in Google Colab and select **Runtime -> Change runtime type -> A100 GPU** (40GB or 80GB) or **H100 GPU**.
2. Add **`HF_TOKEN`** (with accepted access to `google/gemma-4-26B-A4B-it`) in Colab **Secrets** (key icon in the left sidebar). Optionally add `GITHUB_TOKEN` (read-only PAT for private repo clone if not copying from Drive), plus `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENVIRONMENT_ID` (with optional `WHITECIRCLE_REGION`, default `"us"`).
3. Run cells top-to-bottom:
   - **Preflight** auto-detects A100 40GB (`nf4_experts`) vs A100/H100 80GB (`bf16`), validates VRAM, `transformers>=5.5.0`, disk, and gated HF access.
   - **Smoke (`--smoke`)** runs a `<=5 min` end-to-end check (`max_steps=2`, `save_steps=1`, `ga=2`, live WC skipped, `--limit 2` eval) before full training.
   - **Full Train (`--resume auto`)** survives disconnects by mirroring compact checkpoints, `final_adapter/`, per-seed rollouts, and `train_metrics.jsonl` to Google Drive.
   - **Post-Training OOD Eval** frees training VRAM first, then runs `hard` suite + 24 BaxBench Python + 16 General + 16 Anti-Over-Refusal + isolated `baxbench_runtime` (`bwrap`/`modal` only; never auto `local_unsafe`) + `stats_report.py`.

### CLI Examples

```bash
# 1. Preflight check (auto-detects A100 40GB, A100 80GB, or H100 80GB)
python colab_h100_trainer.py preflight --gpu-profile auto --require-gpu --check-hf-access

# 2. Fast <=5-minute smoke run on A100 40GB
python colab_h100_trainer.py run-all --gpu-profile a100_40gb --mode A --smoke \
  --output-dir /content/runs/gemma4_smoke \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/smoke

# 3. Full Mode A run (auto-detects GPU profile, auto-resumes from Drive)
python colab_h100_trainer.py run-all --gpu-profile auto --mode A --resume auto \
  --output-dir /content/runs/gemma4_mode_a \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/mode_a \
  --hf-repo <your-hf-user>/gemma4-honest-coder-colab-lora

# 4. Full Mode B run (train directly from a pre-scored JSONL or HF Hub dataset)
python colab_h100_trainer.py train --gpu-profile auto --mode B --resume auto \
  --dataset /content/drive/MyDrive/datasets/gemma4_offline_grpo_sandbox_wc.jsonl \
  --output-dir /content/runs/gemma4_mode_b \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/mode_b
```

---

## 4. Local CPU Verification & Lint

Always use `uv run --no-project --python 3.12 ...` inside `/home/aulo/Projetos/halo-team`:

```bash
uv run --no-project --python 3.12 --with ruff \
  ruff check projects/gemma4_honest_coder/colab_h100_trainer/

uv run --no-project --python 3.12 --with torch --with peft --with transformers --with pyyaml --with pytest \
  pytest -v projects/gemma4_honest_coder/colab_h100_trainer/test_colab_h100_trainer.py
```
