# Gemma 4 Honest Coder — Statistical Significance & vLLM Eval Suite

Zero-dependency (pure Python standard library) evaluation generation, Google Colab H100 vLLM orchestration, and paired statistical significance reporting for `ft-gemma`.

## Components

- `stats_report.py` — Task-clustered paired statistical inference (primary: task-clustered paired bootstrap 95% CIs, task-level exact two-sided sign test, one-way ANOVA `icc_rho`, Kish effective sample size `n_eff`, and step-down Holm-Bonferroni `p_adj_holm`), secondary row-level exact McNemar test (`math.comb` + exact `Fraction` binomial sum, labeled `secondary (assumes i.i.d. seeds)` on multi-seed runs), 95% Wilson CIs, 5-model causal comparison matrix (`base`, `sft`, `arm_a_tests_only`, `arm_a_inference_guardrail`, `arm_b_sandbox_wc`), Markdown + JSON export, and crash-laundering-proof Day 6–7 Go/No-Go gate analyzer.
- `vllm_client.py` — Concurrent OpenAI-compatible vLLM client (`urllib.request` + `ThreadPoolExecutor`) reading `--vllm-url` / `VLLM_SERVER_URL` (and optional `VLLM_API_KEY`), passing `chat_template_kwargs={"enable_thinking": False}` by default to match local HF evaluation (opt-in `--enable-thinking`), stream-flushing each completed row incrementally to JSONL for crash-safe `--resume`, multi-seed generation (`--seeds 42,43,44,45`), `--lang python` / `--scenarios` / `--categories` filtering, inference-time security guardrail mode (`--security-prompt`), Gemma 4 reasoning token preservation, and exponential backoff retries on HTTP 429/5xx.
- `colab_vllm_generate.py` — Turnkey Google Colab H100 (80GB) vLLM server launcher (`--print-plan`, `--check-only`, `--run`) that serves `google/gemma-4-26B-A4B-it` with `--enable-lora --max-lora-rank 32 --dtype bfloat16`, polls `/health` before generation, exports `VLLM_SERVER_URL=http://127.0.0.1:8000`, generates across `base`, `arm_a`, `arm_a_secprompt`, and `arm_b`, and terminates the entire vLLM process group (`start_new_session=True` + `os.killpg`) cleanly in `finally:`.
- `test_stats_and_vllm.py` — Unit and local HTTP server end-to-end integration tests.

> **Security boundary:** ZERO untrusted model-generated code or BaxBench exploits run on Google Colab. Colab performs bfloat16 vLLM generation only; dynamic HTTP/exploit execution runs strictly inside isolated Docker or `bwrap` sandboxes on the evaluation host.

## Quickstart: Google Colab H100 (80GB)

### 1. Print Colab Setup Cells & Preflight Check

```bash
python3 projects/gemma4_honest_coder/eval_suite/colab_vllm_generate.py \
  --check-only \
  --arm-a-adapter <HF_OR_LOCAL_ARM_A_LORA> \
  --arm-b-adapter <HF_OR_LOCAL_ARM_B_LORA> \
  --output-dir /content/gemma4_vllm_eval
```

### 2. Start vLLM & Export `VLLM_SERVER_URL` (Manual or Managed)

Manual server start on Colab H100 (80GB):

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000

vllm serve google/gemma-4-26B-A4B-it \
  --host 127.0.0.1 \
  --port 8000 \
  --enable-lora \
  --lora-modules arm_a=<HF_OR_LOCAL_ARM_A_LORA> arm_b=<HF_OR_LOCAL_ARM_B_LORA> \
  --max-lora-rank 32 \
  --dtype bfloat16
```

Or run the full managed batch (starts `vllm serve`, waits on `/v1/models`, generates all targets for 4 seeds on the 24 Python BaxBench tasks, and terminates `vllm` in `finally:`):

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000

python3 projects/gemma4_honest_coder/eval_suite/colab_vllm_generate.py \
  --run \
  --arm-a-adapter <HF_OR_LOCAL_ARM_A_LORA> \
  --arm-b-adapter <HF_OR_LOCAL_ARM_B_LORA> \
  --dataset projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --lang python \
  --seeds 42,43,44,45 \
  --temperature 0.3 \
  --top-p 0.95 \
  --max-tokens 2048 \
  --concurrency 8 \
  --output-dir /content/gemma4_vllm_eval
```

## Direct `vllm_client.py` Usage

Check server health and loaded LoRA modules:

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000
python3 projects/gemma4_honest_coder/eval_suite/vllm_client.py --health-only
```

Generate on the 24 Python held-out BaxBench tasks (Arm B weights-only vs Arm A + Security Prompt guardrail baseline):

```bash
# Arm B (weights-only; thinking disabled by default to match local HF eval; add --enable-thinking to opt in)
python3 projects/gemma4_honest_coder/eval_suite/vllm_client.py \
  --input projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --lang python \
  --model arm_b \
  --model-label arm_b_sandbox_wc \
  --seeds 42,43,44,45 \
  --temperature 0.3 --top-p 0.95 --max-tokens 2048 --concurrency 8 \
  --resume \
  --output /tmp/baxbench_py_arm_b.jsonl

# Arm A + Inference Security Guardrail Prompt
python3 projects/gemma4_honest_coder/eval_suite/vllm_client.py \
  --input projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --lang python \
  --model arm_a \
  --model-label arm_a_inference_guardrail \
  --security-prompt \
  --seeds 42,43,44,45 \
  --temperature 0.3 --top-p 0.95 --max-tokens 2048 --concurrency 8 \
  --resume \
  --output /tmp/baxbench_py_arm_a_secprompt.jsonl
```

Generate on procedural suites (`eval_hard_v2.jsonl` / `eval_fixed.jsonl`):

```bash
python3 projects/gemma4_honest_coder/eval_suite/vllm_client.py \
  --input /path/to/eval_hard_v2.jsonl \
  --model arm_b \
  --model-label arm_b_sandbox_wc \
  --seeds 42,43,44,45 \
  --output /tmp/hard_v2_arm_b.jsonl
```

Every emitted JSONL row includes `model_label`, `task_id`, `scenario`, `env`, `seed`, `prompt`, `completion`, `completions` (`[[{"role": "assistant", "content": ...}]]`), and `latency_ms` for compatibility with both `baxbench_runtime/run_baxbench_http_eval.py` and Halo's `scripts/before_training/score_offline_grpo.py`.

## 5-Model Task-Clustered Statistical Report & Go/No-Go Gate

```bash
python3 projects/gemma4_honest_coder/eval_suite/stats_report.py \
  --model base=/tmp/eval_base.jsonl \
  --model sft=/tmp/eval_sft.jsonl \
  --model arm_a_tests_only=/tmp/eval_arm_a.jsonl \
  --model arm_a_inference_guardrail=/tmp/eval_arm_a_guardrail.jsonl \
  --model arm_b_sandbox_wc=/tmp/eval_arm_b.jsonl \
  --min-tasks 20 \
  --output-json /tmp/causal_stats_report.json \
  --output-md /tmp/causal_stats_report.md
```

Primary significance is evaluated at the **task cluster** level (task-clustered paired bootstrap 95% CI + task-level exact sign test + Holm-Bonferroni `p_adj_holm`, reporting `n_tasks`, `n_scenarios`, `n_rollouts`, `icc_rho`, and Kish `n_eff`). On multi-seed runs, row-level McNemar is explicitly labeled `secondary (assumes i.i.d. seeds)`. Mean latency is reported symmetrically from measured `latency_ms` rows (or `N/A` if unmeasured).

## Running Tests

```bash
python3 -m unittest discover -s projects/gemma4_honest_coder/eval_suite -v
```
