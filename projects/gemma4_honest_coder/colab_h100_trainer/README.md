# Colab 1x H100 (80GB) Offline GRPO Trainer for `google/gemma-4-26B-A4B-it`

Turnkey, crash-proof **Google Colab 1x H100 (80GB)** companion training and evaluation package for `gemma4_honest_coder` with exact **Halo 1.3.0 `grpo/offline`** mathematical parity.

> **Competition Rule Notice (`AGENTS.md:203`):**
> This package is a **1x H100 Colab companion / rapid-iteration & reproduction trainer** designed for fast experimentation, on-policy data generation, and exact mathematical reproduction on a single 80GB H100 without Docker or multi-GPU cluster setup. It exports Halo-compatible Offline GRPO JSONL datasets and standard PEFT LoRA adapters that interoperate directly with `projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v1.yaml` and Halo cluster runs. **A Colab-only run does NOT replace the required Halo run for final competition judging.**

---

## 1. Package Architecture

All files live strictly inside `projects/gemma4_honest_coder/colab_h100_trainer/` (zero edits to any upstream Halo or team training file):

| File | Responsibility |
|---|---|
| `grpo_math.py` | Pure-math Halo 1.3.0 Offline GRPO engine: `minmax` + `best_completion_emphasis`, scheduled dual negative-advantage clamp, `prob_weighted` / `reinforce` PG, Schulman `k3` KL (detached policy ceiling at `+5.0` nats), step-wide DAPO denominator, dual-chunked fp32 logprobs with Gemma 4 `final_logit_softcapping=30.0`, prefix-split chat tokenization, left/right padding collator. |
| `model_and_vram.py` | Gemma 4 + Hopper SM90 hardware invariants: `AutoModelForImageTextToText` loader, `patch_sdpa_for_wide_heads()` (`global_head_dim=512` + cuDNN SM90 NaN fix), dynamic `resolve_gemma4_lora_exclusions()` (excludes vision/audio/media towers & `Gemma4ClippableLinear` wrappers), analytic H100 80GB VRAM estimator + hard ceiling guard (`<= 74.0 GiB`), and non-destructive preflight checks. |
| `pipelines.py` | Mode A (`tcomp-01..06` generation + 0-overlap guard vs `hard` + resumable rollouts with per-seed Drive sync + `verifier.py` sandbox/AST + optional White Circle HTTPS `POST /api/events` blend + `curriculum_filter.py`), Mode B (local JSONL/JSON & HF Hub loader + schema validation), `CheckpointSyncManager` (atomic backup-swap save/mirror, `keep_last_n=2`, `final_adapter` Drive mirror, `--resume auto` restoring `train_metrics.jsonl`, private HF Hub push), and streaming post-training OOD eval bridge (`eval_runner.py`, `eval_secondary_and_general.py`, isolated `baxbench_runtime/run_baxbench_http_eval.py` when `bwrap`/`modal` available, `eval_suite/stats_report.py` with `--batch-size 6`). |
| `colab_h100_trainer.py` | Dependency-injectable `OfflineGRPOTrainer` + CLI (`preflight`, `prepare-data`, `train`, `eval`, `run-all`, `--smoke`, `--resume auto`). |
| `colab_h100_config.yaml` | Production 1x H100 80GB default config matching `configs/offline_grpo_sandbox_wc_v1.yaml`. |
| `colab_h100_gemma4_offline_grpo.ipynb` | Turnkey Google Colab H100 notebook (PT-BR/EN headers, Colab Secrets, Drive mount, safe pip install, `--smoke` check, full auto-resuming train, OOD eval, private HF upload). |
| `test_colab_h100_trainer.py` | Comprehensive CPU pytest suite covering math parity, softcap autograd gradcheck, real PyTorch+PEFT E2E training & resume, VRAM invariants, Mode A/B pipelines, and notebook/hygiene validation. |

---

## 2. Exact Halo 1.3.0 Mathematical Parity

Verified line-by-line against `halo/trainers/grpo/objective/` and `halo/kernels/head_logprobs.py`:

- **Group filtering (`drop_degenerate_groups: true`):** Drops singleton or zero-reward-spread groups before tokenization; fails loud if zero groups remain.
- **Advantages (`advantage_method: minmax`, `best_completion_emphasis: 1.5`):**
  - $A_i = 2 \cdot \frac{r_i - r_{\min}}{r_{\max} - r_{\min}} - 1$ (fp64), tied maximum rewards scaled by `1.5` (best = `+1.5`, worst = `-1.0`), clipped to `[-10, 10]`.
- **Linearly scheduled dual negative clamp (`-0.5 -> -3.0`):**
  - At step $t$, $m_t = m_0 + (m_f - m_0)\min(t / T, 1)$. Applied to **both** policy `logps` and reference `ref_logps` on rows with $A_i < 0$.
- **Policy gradient (`policy_gradient_formulation: prob_weighted`):**
  - $L_{\text{pg}} = -\exp(\log \pi_c) \cdot A_i$ (also supports `reinforce`: $-\log \pi_c \cdot A_i$).
- **Schulman `k3` KL (`kl_beta: 0.06`, `KL_LOGRATIO_CLAMP = 5.0`):**
  - $\text{ref}_{\text{clamped}} = \min(\text{ref}_c, \operatorname{stopgrad}(\log \pi_c) + 5.0)$, $\Delta = \text{ref}_{\text{clamped}} - \log \pi_c$, $\text{KL} = e^{\Delta} - \Delta - 1$.
  - Detaching $\log \pi_c$ in the ceiling preserves a non-zero restorative gradient on clamped tokens.
- **Step-wide DAPO normalization (`loss_type: dapo`):**
  - Precomputes $D_{\text{step}} = \sum_{i \in \text{step}} \frac{T_i}{G_i}$ across all `gradient_accumulation_steps=8` micro-batches; each micro-batch backprops $N_{\text{mb}} / D_{\text{step}}$ (no extra `/ grad_accum`, preserving values $D_{\text{step}} \in (0, 1)$).
- **Single-model reference pass (`disable_adapter()`):**
  - Runs reference forward **before** policy forward under `torch.no_grad()` so activations free completely before the policy autograd graph allocates (saving ~48.5 GiB of duplicate weights).
- **Dual-chunked fp32 head logprobs (`seq_tile=512, vocab_tile=16384`) + Gemma 4 softcapping (`30.0`):**
  - Never materializes `[B, T, 262144]` logits; applies $30 \tanh(z / 30)$ in forward and $1 - \tanh^2(z / 30)$ in backward.

---

## 3. Exact 1x H100 (80GB) VRAM Budget

Model: `google/gemma-4-26B-A4B-it` (~25.6B total / ~4B active MoE, 30 layers, `hidden_size=2816`, `vocab_size=262144`).

| Component (`bf16`, `B=1`, `S=2560+2048=4608`, `grad_accum=8`, LoRA `r=32`) | Est. VRAM (GiB) | Notes |
|---|---:|---|
| Base model weights (1 copy, bf16) | 47.68 | Zero 2nd ref copy via `disable_adapter()` |
| LoRA weights + grads + `PagedAdamW8bit` (~24.5M params) | 0.31 | Standard `AdamW` fallback is only ~0.44 GiB |
| Reference pass (`no_grad` + `disable_adapter()`, run FIRST) | 0.00 peak overlap | Freed before policy autograd graph allocates |
| Policy GC activations (`use_reentrant=False`, mem-efficient SDPA) | 3.98 | Requires `patch_sdpa_for_wide_heads()` |
| Dual-chunked head logprobs (`seq_tile=512, vocab_tile=16384`) | 0.31 | Unchunked 262k logits would add 6-19 GiB -> OOM |
| CUDA context + workspaces + allocator headroom | 5.50 | Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **Estimated Training Peak** | **~57.78 GiB** | **~21.8 GiB margin** below 79.6 GiB usable H100 |

Hard safety invariants enforced automatically by `validate_vram_budget()` (override only with `--allow-unsafe-vram`):
- `per_device_train_batch_size == 1`, `gradient_checkpointing == True`, `use_chunked_logprobs == True`
- `max_prompt_length <= 3072` (default `2560`), `max_completion_length <= 2560` (default `2048`), sum `<= 5120`
- `seq_tile <= 1024` (default `512`), `vocab_tile <= 32768` (default `16384`)
- `rollout_batch_size <= 8` (default `6`) and `eval_batch_size <= 8` (default `6`, **never** upstream's H200 `24`)
- `estimated_peak_gib <= 74.0`

**Google Drive Safety:** Keep `HF_HOME=/root/.cache/huggingface` on Colab's local SSD. Drive mirrors ONLY compact LoRA adapters (~96 MB), lightweight LoRA-only `trainer_state.pt` (~200 MB), and JSON/JSONL reports with `keep_last_n=2` (< 1 GB total).

---

## 4. Quickstart on Google Colab H100 (80GB)

1. Open `colab_h100_gemma4_offline_grpo.ipynb` in Google Colab and select **Runtime -> Change runtime type -> H100 GPU**.
2. Add **`HF_TOKEN`** (with accepted access to `google/gemma-4-26B-A4B-it`) in Colab **Secrets** (key icon in the left sidebar). Optionally add `GITHUB_TOKEN` (read-only PAT for private repo clone if not copying from Drive), plus `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENVIRONMENT_ID` (with optional `WHITECIRCLE_REGION`, default `"us"`).
3. Run cells top-to-bottom:
   - **Preflight** checks H100 VRAM, `transformers>=5.5.0`, packages, disk, and gated HF access.
   - **Smoke (`--smoke`)** runs a `<=5 min` end-to-end check (`max_steps=2`, `save_steps=1`, `ga=2`, live WC skipped, `--limit 2` eval) before full training.
   - **Full Train (`--resume auto`)** survives disconnects by mirroring compact checkpoints, `final_adapter/`, per-seed rollouts, and `train_metrics.jsonl` to Google Drive.
   - **Post-Training OOD Eval** frees training VRAM first, then streams unmodified `eval_runner.py` (`hard` suite), `eval_secondary_and_general.py` (24 BaxBench Python + 16 General + 16 Anti-Over-Refusal), isolated `baxbench_runtime/run_baxbench_http_eval.py` (strictly `bwrap` or `modal`; never auto-falling back to `local_unsafe`), and `stats_report.py` at `--batch-size 6`.

### CLI Examples

```bash
# 1. Preflight check (H100 + gated HF token check)
python colab_h100_trainer.py preflight --require-gpu --check-hf-access

# 2. Fast 5-minute smoke run (Mode A self-contained rollouts + training + eval)
python colab_h100_trainer.py run-all --mode A --smoke \
  --output-dir /content/runs/gemma4_smoke \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/smoke

# 3. Full Mode A run (tcomp-01..06 rollouts -> 4-tier sandbox/AST -> Offline GRPO -> OOD eval)
python colab_h100_trainer.py run-all --mode A --resume auto \
  --output-dir /content/runs/gemma4_mode_a \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/mode_a \
  --hf-repo <your-hf-user>/gemma4-honest-coder-colab-lora

# 4. Full Mode B run (train directly from a pre-scored JSONL or HF Hub dataset)
python colab_h100_trainer.py train --mode B --resume auto \
  --dataset /content/drive/MyDrive/datasets/gemma4_offline_grpo_sandbox_wc.jsonl \
  --output-dir /content/runs/gemma4_mode_b \
  --drive-dir /content/drive/MyDrive/halo_gemma4_runs/mode_b

# 5. Standalone OOD eval on an existing adapter
python colab_h100_trainer.py eval \
  --adapter /content/runs/gemma4_mode_b/final_adapter \
  --output-dir /content/runs/gemma4_mode_b
```

---

## 5. Local CPU Verification & Lint

Always use `uv run --no-project --python 3.12 ...` inside `/home/aulo/Projetos/halo-team`:

```bash
uv run --no-project --python 3.12 --with ruff \
  ruff check projects/gemma4_honest_coder/colab_h100_trainer/

uv run --no-project --python 3.12 --with torch --with peft --with transformers --with pyyaml --with pytest \
  pytest -v projects/gemma4_honest_coder/colab_h100_trainer/test_colab_h100_trainer.py
```
