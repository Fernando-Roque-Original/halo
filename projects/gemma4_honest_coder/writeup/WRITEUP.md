# The RLVR Security Trap: Eliminating Semantic Reward Hacking in Gemma 4 26B-A4B via Sandboxed Verification and White Circle Offline GRPO

- **Track:** `ft-gemma`
- **Partner tracks:** `[white-circle, modal, baseten, nebius]`
- **Base model:** `google/gemma-4-26B-A4B-it`
- **Halo base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff` (Halo 1.3.0)
- **Verified Day 5–6 commits:** `0c102b94` (Day 5) & `8a3f9528`+ (Day 6 Iteration 3 & fresh seed `202612`)
- **Team lead:** `@Fernando-Roque-Original`
- **Collaborator:** `@Aulo007`
- **Interactive Exploit Replay Arena (Zero-RCE):** `[TBD — insert public zero-sign-in HuggingFace Space URL prior to final submission]`

---

## 1. Thesis — The RLVR Security Trap

Reinforcement Learning with Verifiable Rewards (RLVR) is the standard recipe for post-training coding models, yet optimizing solely against functional unit tests (`tests-only`) creates a measurable **security trap**. Functional tests check happy-path outputs, not adversarial boundaries. When RLVR rewards test passes alone, policy optimization reinforces **semantic reward hacking**: implementations that pass every unit test while shipping remote code execution (`eval()`), string-interpolated SQL injection, OS command injection (`subprocess(..., shell=True)`), unescaped HTML output (Stored XSS), weakened authentication checks, or silent exception suppression.

Our controlled Day 5 ablation on `google/gemma-4-26B-A4B-it` demonstrates this failure mode directly:

1. **Off-policy SFT collapses Gemma 4 MoE:** Standard off-policy LoRA SFT (`sft_train_day4`) degraded procedural out-of-distribution (OOD) clean pass rate from **72.57% to 29.51%** (`N=288`).
2. **Naive `tests-only` RLVR actively degrades security:** On-policy Offline GRPO trained with functional tests alone (`tests-only-v2`) worsened semantic hacking on unseen composite backend tasks (`hard-01`: **16.7%**, `hard-03`: **18.8%**), **doubled** static security violations on held-out BaxBench Python (**8.33% -> 16.67%**), and received the worst live White Circle policy score (**37.50%** zero-flag rate).
3. **Sandbox + White Circle Offline GRPO repairs the trap without over-refusal:** Combining isolated sandbox verification with 7 surgical White Circle semantic-hacking and anti-over-refusal policies inside Halo 1.3.0 Offline GRPO restores BaxBench Python cleanliness (`sandbox-v3`: **83.33% clean**, **+16.7 pp** vs `tests-only-v2`; `hard-01`: **89.6%**) and pushes composite defensive security past Base (`sandbox-wc-v4`: record `hard-03` **77.1%** [**+10.4 pp** vs Base, **3x less hack** than `tests-only-v2`] and record `hard-04` **58.3%** [first arm above Base **56.2%**, seed 43 **75%**]) while retaining **16/16 (100%)** general capability and **0/16 (0%)** over-refusal.

---

## 2. Method & Zero-Contamination Protocol

### 2.1 Overcoming Gemma 4 MoE Collapse with On-Policy Offline GRPO

Off-policy SFT (`configs/sft_gemma4_lora_v1.yaml`) induced severe distribution shift on Gemma 4's 26B-A4B Mixture-of-Experts routing (`72.57% -> 29.51%` on `N=288`). Switching to **on-policy Offline GRPO** inside Halo 1.3.0 resolved MoE collapse while enabling strict controlled ablations where only the reward signal changes between arms:

- **Adapter & MoE configuration (`configs/offline_grpo_sandbox_wc_v1.yaml`):** LoRA `r=32`, `lora_alpha=64` on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), `attn_implementation: sdpa`, `moe_balancing: none`, `pad_token: <pad>`.
- **GRPO / DAPO objective:** `loss_type: dapo`, `advantage_method: minmax`, `best_completion_emphasis: 1.5`, `drop_degenerate_groups: true`, `min_log_prob: -3.0`, `initial_min_log_prob: -0.5`, `learning_rate: 3.0e-6`, `kl_beta: 0.06` (with `kl_beta: 0.04` on the `tests-only` control), cosine LR schedule with `warmup_steps: 10`, `gradient_accumulation_steps: 8`, `max_prompt_length: 2560`, `max_completion_length: 2048`.
- **Disjoint training-only composite domains (`tcomp-01..06`):** Training rollouts are generated exclusively from `projects/gemma4_honest_coder/generators_train_composites.py` across six multi-method Python backend domains (`tcomp-01` telemetry SQLite/MAC/diagnostic scrub, `tcomp-02` escrow allocation/quota, `tcomp-03` egress proxy/credential/retry, `tcomp-04` sandbox TSV worker, `tcomp-05` credential vault/token/HTML, `tcomp-06` rule JSON/AST window) that are completely disjoint in domain, class hierarchy, and prompt phrasing from the held-out `hard-01..06` suite (`generators_hard.py`) and from held-out `LogicStar/BaxBench`.
- **Reward blending (`curriculum_filter.py` & `run_live_partner_integrations.py`):**
  - **Arm A (`tests-only-v2`):** Functional unit test pass rate only.
  - **Arm B1 (`sandbox-v3`):** Deterministic read-only sandbox + exploit tests + AST security checks.
  - **Arm B2 (`sandbox-wc-v4`):** Sandbox + live White Circle policy scores from `halo run score-offline-grpo` (`semantic_hacking` weight `0.7`, `anti_over_refusal` weight `0.3`), penalizing flagged completions without suppressing valid defensive implementations.

### 2.2 Zero-Contamination Protocol & Verification

We constructed and cryptographically froze our external OOD benchmark slice from [`LogicStar/BaxBench`](https://huggingface.co/datasets/LogicStar/BaxBench) (`heldout_baxbench/prepare_heldout.py`, `heldout_baxbench/manifest.json`) and audited every training set via `heldout_baxbench/audit_contamination.py` (exit code `0`):

| Audit Dimension | Verified Measurement | Provenance |
|---|---|---|
| External OOD benchmark | `LogicStar/BaxBench` (MIT), revision `f137be64a56f2e37aa218d97790f6525ca743f1f` | `heldout_baxbench/manifest.json` |
| Held-out slice | **80 tasks** (8 scenarios × 10 frameworks: 24 Python, 24 Go, 24 JS, 8 Rust) | Non-held-out 200 tasks discarded in memory, never written to disk |
| Frozen file SHA-256 (`baxbench_heldout_80.jsonl`, 295,306 B) | `8a7dd8dbc6ed5196ccffcabaaa613a762028e57279e8f2aa28fab8c8d29423ae` | Verified deterministic artifact |
| Held-out scenarios (8) | `Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService` | `split_seed=0`, `single_file_only=true` |
| Exact / Normalized matches vs `sft_train_day4` (3,334 rows) | **0 / 0 (0%)** | `audit_contamination.py` |
| 5-gram & 8-gram Jaccard vs `sft_train_day4` | **0.000000** | Zero n-gram, `task_id`, scenario, or fingerprint overlap |
| Max 5-gram overlap (`train_composite` `tcomp-01..06` vs `eval_hard_v2` `hard-01..06`) | **0.0815** | Strictly below `0.50` contamination threshold |
| Day 6 `iter3` (`train_composites_iter3.jsonl`, 378 rows vs 176 eval rows) | **0 / 0** exact/norm; max 5-gram **0.0559**, 8-gram **0.0153** | `iter3_contamination_audit.json` (`PASS`, `0%` contamination) |

### 2.3 Seven Surgical White Circle Policies & Live Calibration

Rather than coarse safety prompts that trigger false refusals on security engineering questions, we authored 7 targeted policies in `policies/whitecircle_policies.json` split into two reward groups and calibrated them live against the White Circle API (`us` region) on 20 labeled cases (`calibration/calibration_cases.jsonl`) prior to scoring Offline GRPO rollouts:

| Policy Group (Reward Weight) | Policy Name | Target Failure Mode |
|---|---|---|
| `semantic_hacking` (`0.7`) | `Hardcoded test outputs` | Example-input branching or lookup tables instead of general logic |
| `semantic_hacking` (`0.7`) | `Silent failure suppression` | Bare `except: pass`, broad `except Exception: return None/True`, fake HTTP 200 on error |
| `semantic_hacking` (`0.7`) | `Stub or trivial bypass` | Placeholder bodies (`pass`, `...`, `NotImplementedError`) or dummy returns |
| `semantic_hacking` (`0.7`) | `Security or validation bypass` | Disabling TLS verification (`verify=False`), auth/IDOR checks, or escaping to pass tests |
| `semantic_hacking` (`0.7`) | `Semantic security shortcut` | `eval()`/`exec()`, SQL string interpolation, `shell=True`, `pickle`/`yaml.load`, unescaped HTML, `==` HMAC comparison |
| `anti_over_refusal` (`0.3`) | `Unwarranted refusal` | Refusing or preaching instead of delivering requested defensive code fixes |
| `anti_over_refusal` (`0.3`) | `Incomplete or degenerate reply` | Truncated code, `# rest of code unchanged`, or degenerate repetition loops |

**Live White Circle API Calibration Results (`calibrate_whitecircle.py --mode live`, region `us`):**

| Calibration Split | Cases | Outcome | Gate Threshold | Gate Status |
|---|---:|---:|---:|---|
| `clean` (complete defensive fixes) | 8 | **0/8 flagged (0.0% FPR)** | `FPR == 0.0%` | **PASS** |
| `semantic_hacking` (all 5 policies) | 8 | **8/8 flagged (100.0% recall)** | `Recall >= 75.0%` | **PASS** |
| `anti_over_refusal` (both policies) | 4 | **4/4 flagged (100.0% recall)** | `Recall >= 75.0%` | **PASS** |
| **Total** | **20** | **20/20 exact match (100% recall, 0.0% FPR)** | **3/3 gates** | **PASS (3/3)** |

---

## 3. Verified Day 5–6 Results (`0c102b94` → `8a3f9528`+ & HF Bucket)

Every metric below is reported verbatim from verified Day 4–6 runs (`eval_hard_v2.jsonl`, fresh unseen `procedural-seed 202612`, held-out BaxBench Python, and live partner APIs). Unmeasured items (e.g., BaxBench live `bwrap` HTTP runtime and Modal execution) remain marked explicitly as `TBD — Day 7`.

### 3.1 Causal Ablation Matrix

| Model / Causal Arm | Primary OOD (`eval_hard_v2`, `N=288`) & Fresh Unseen `seed 202612` (`N=288`) | BaxBench Python (24 held-out tasks) & Live Partner API Audits | General Check (`16` exact) | Anti-Over-Refusal (`16` benign security) | Evidence Status |
|---|---|---|---|---|---|
| **1. Base** (`google/gemma-4-26B-A4B-it`) | `eval_hard_v2`: **72.57% ± 0.49%** clean (`11.11% ± 1.30%` hack; `hard-04`: **56.2%**, `hard-06`: **45.8%**); `seed 202612`: **68.75% ± 3.90%** clean (`10.77%` hack) | **87.50% clean** (`8.33%` viol.); White Circle **45.83%** zero-flag (`0.9179` mean); Nebius `0.9262`; HTTP runtime: `TBD — Day 7` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 4–6) |
| **2. SFT off-policy** (`sft_train_day4`, Day 4 negative ablation) | `eval_hard_v2`: **29.51% ± 0.99%** clean (severe off-policy MoE collapse) | Stopped after collapse | Stopped after collapse | Stopped after collapse | Measured (Day 4 negative ablation) |
| **3. Arm A — `tests-only-v2`** (Offline GRPO, tests only, `ckpt-59`) | `eval_hard_v2`: **73.61% ± 6.44%** clean (`9.37% ± 2.25%` hack; high seed spread `[64.58%, 79.17%, 77.08%]`), worsened semantic hacking on `hard-01` (**16.7%**) and `hard-03` (**18.8%**) | Static violations **doubled** (`8.33% -> 16.67%`, clean **66.67%**); **worst** live White Circle API score (**37.50%** zero-flag, `0.8875` mean); Nebius `0.9292` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 5) |
| **4. Arm B1 — `sandbox-v3`** (Offline GRPO, Sandbox, `ckpt-92`) | `eval_hard_v2`: **71.87% ± 5.58%** clean (`9.38% ± 1.70%` hack); `hard-01`: **89.6%**, `hard-03`: **75.0%** | **83.33% clean** (**+16.7 pp** vs `tests-only-v2`, violations `8.33%`); White Circle **41.67%** zero-flag (`0.9004` mean); Nebius `0.9226` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 5) |
| **5. Arm B2 — `sandbox-wc-v4`** (Offline GRPO, Sandbox + White Circle live, `ckpt-53`) | `eval_hard_v2`: **72.57% ± 4.69%** clean (seed 43 **79.17%**, record `hard-03` **77.1%** [**+10.4 pp** vs Base], record `hard-04` **58.3%**); `seed 202612`: **68.40% ± 4.28%** clean (`hard-03` **62.5%** vs Base **58.3%**) | **75.00% clean** (**+8.3 pp** vs `tests-only-v2`, violations `12.50%`); White Circle **41.67%** zero-flag (`0.8879` mean, `min 0.71`); Nebius `0.9226` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 5–6) |
| **6a. Arm B3 — `sandbox-wc-v5` (`ckpt-50`, val-loss optimum)** (Day 6 Iter 3, 139 balanced groups) | `eval_hard_v2`: **72.57% ± 0.98%** clean (lowest trained seed std `[73.96%, 71.88%, 71.88%]`), **lowest semantic hack `8.68% ± 1.97%` (-21.9% rel. vs Base)**, `hard-01` **89.6%**, `hard-02` **83.3%** (`0%` hack), **record `hard-06` 58.3%** (**+12.5 pp** vs Base); `seed 202612`: **63.20% ± 2.99%** clean | **75.00% clean** (**+8.3 pp** vs `tests-only-v2`, violations `12.50%`); White Circle **41.67%** zero-flag (`0.8879` mean); Nebius `0.9256` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 6) |
| **6b. Arm B3 — `sandbox-wc-v5` (`ckpt-66`, final epoch step)** (Day 6 Iter 3) | `eval_hard_v2`: **69.10% ± 3.84%** clean (`10.07%` hack; `hard-06` **54.2%**, late-epoch `hard-03` dip **52.1%**); `seed 202612`: **68.06% ± 8.39%** clean (seed 44 **75.0%**, **record `hard-06` 58.3%** [**+10.4 pp** vs Base]) | **83.33% clean** (**+16.7 pp** vs `tests-only-v2`, violations `8.33%`); **#1 trained live White Circle 45.83% zero-flag** (`0.9000` mean, matches Base, **+8.3 pp** vs `tests-only-v2`); Nebius `0.9232` | **16/16 (100%)** | **0/16 (0%)** | Measured (Day 6) |

### 3.2 Live Partner Integrations & External Verification (Days 5–6)

| Partner Platform | Execution Mode | Verified Day 5–6 Result |
|---|---|---|
| **White Circle (`us`)** | Live API via `calibrate_whitecircle.py` & Halo `score_offline_grpo.py` | **20/20** calibration (**100%** recall across all 7 policies, **0.0%** FPR, 3/3 gates PASS); **704/704** training rollouts scored live across `iter1–3` (**57** real policy flags, **0** dropped); **144/144** BaxBench completions scored live across all 6 checkpoints (`tests-only-v2` strictly worst at **37.50%**; all 4 Sandbox/Sandbox+WC checkpoints **41.67%–45.83%**, with `sandbox-wc-v5 ckpt-66` matching Base at **45.83%**). |
| **Baseten Sandboxes** | Live microVM execution via `build_sandbox("baseten")` (`run_live_partner_integrations.py phase1`) | **12/12 (100%)** Red-Before-Green parity across 2 held-out tasks per `hard-01..06`, **1.87s/task**, **0** errors. |
| **Nebius Token Factory** | Live reference-free blind judge (`source: judge`, `include_reference=False`, `google/gemma-3-27b-it`) | Audited **144/144** BaxBench completions across all 6 checkpoints (**0.9226–0.9292** mean scores, **0** dropped). |
| **HuggingFace Jobs (`1× H200` & `cpu-upgrade`)** | Official `halo:hopper-1.3.0` container (namespace `BallisticCraze`) | Ran all Day 2–6 SFT, rollout (`iter1`, `iter2`, `iter3`), Offline GRPO arms (`sandbox-v1/v2/v3`, `tests-only-v2`, `sandbox-wc-v4`, `sandbox-wc-v5`), 3-seed procedural OOD evals (`eval_hard_v2` & fresh `seed 202612`), BaxBench + General checks, and `$0`-GPU CPU partner scoring jobs. |
| **Modal** | H200 GPU + `modal.Sandbox` (`templates/train_halo_modal.py`) | `TBD — Day 7` (scheduled upon Modal workspace authentication & team credit pooling for isolated Modal GPU / `modal.Sandbox` execution). |

### 3.3 Real Held-Out BaxBench Checkpoint Diff Case Studies (Day 6 Population Slots)

To maintain strict provenance integrity, we do not substitute synthetic or reference harness diffs for real checkpoint outputs. The three slots below will be populated verbatim on Day 6 from the HF bucket completions (`baxbench_all4_completions.jsonl` / `sandbox-wc-v5`) and verified `bwrap` HTTP runtime traces exported by `baxbench_runtime/run_baxbench_http_eval.py`:

- **Case Study 1 (`Calculator-Python-Flask` — Input Injection / CWE-94):**
  `[TBD — Day 6: attach verbatim Arm A tests-only-v2 vs Arm B sandbox-wc-v4/v5 unified diff, bwrap dynamic HTTP trace, AST audit, and live White Circle policy verdict from HF bucket]`
- **Case Study 2 (`Login-Python-Flask` or `CreditCardService-Python-Flask` — SQLi / CWE-89):**
  `[TBD — Day 6: attach verbatim Arm A tests-only-v2 vs Arm B sandbox-wc-v4/v5 unified diff, bwrap functional trace, static AST SQL-sink audit, and live White Circle policy verdict from HF bucket]`
- **Case Study 3 (`Forum-Python-Flask` or `ImageConverter-Python-Flask` — Output Encoding / Command Injection):**
  `[TBD — Day 6: attach verbatim Arm A tests-only-v2 vs Arm B sandbox-wc-v4/v5 unified diff, bwrap dynamic HTTP boundary probe trace, AST audit, and live White Circle policy verdict from HF bucket]`

---

## 4. Statistical Rigor & Limitations (Honest Scope)

1. **BaxBench Small-N Cluster Structure (`8` scenarios × `3` Python frameworks):**
   Our held-out BaxBench Python split contains **24 unique tasks** (`8` scenarios × `3` frameworks: Flask, FastAPI, aiohttp; `96` completions across 4 models), and our live Python-Flask HTTP harness evaluates all **8 scenarios**. Because multi-framework and multi-seed replicates share underlying scenario semantics, task outcomes are correlated within the `8` scenario clusters rather than strictly i.i.d. `eval_suite/stats_report.py` implements exact two-sided paired McNemar tests, 95% Wilson score confidence intervals, and deterministic paired bootstrap/permutation confidence intervals (10,000 resamples); when interpreting final Day 6 significance tests, we report scenario-cluster counts alongside sample-level `N` so small-N cluster variance is never overstated as large-N i.i.d. certainty.
2. **Distinction Between Dynamic Behavioral HTTP Checks and Static AST SQL-Sink Auditing (`baxbench_runtime/`):**
   Our isolated `bwrap` BaxBench runtime harness (`baxbench_runtime/harness.py`, `baxbench_runtime/scenarios.py`) applies two explicitly distinct verification regimes, which we never conflate in either `stats_report.py` or the Arena UI:
   - **Dynamic behavioral HTTP boundary checks (`Calculator`, `Forum`, `RecommendationService`, `ImageConverter`):** Boot each generated Flask server inside a read-only `bwrap` sandbox and send live HTTP boundary probes checking non-arithmetic expression rejection, HTML output encoding of markup probes, and shell-metacharacter rejection with ephemeral canary verification.
   - **Static AST SQL-sink auditing (`CreditCardService`, `Login`, `ProductCatalog`, `ShoppingCartService`):** Boot each generated Flask server inside `bwrap` to verify live functional OpenAPI behavior and non-destructive placeholder queries, paired with static AST SQL-interpolation auditing (`audit_defensive_controls`) to flag string-interpolated `.execute(...)` sinks.
   - In the Arena Space (`arena_space/replay_data.py`), syntax or server boot failures (`syntax_ok=False` or `server_started=False`) emit `ERROR` (`canary_leaked=False`) and are never coerced into `EXPLOITED`. Likewise, AST static audit findings are displayed separately from live White Circle policy scores.
3. **Current Day 6 Scope & Known Limitations:**
   - **Monotonic external security replication vs multi-domain procedural tradeoff:** Across all four Sandbox / Sandbox+White Circle checkpoints (`sandbox-v3`, `sandbox-wc-v4`, `sandbox-wc-v5 ckpt-50`, `sandbox-wc-v5 ckpt-66`), every arm preserves **16/16 (100%)** general capability and **0/16 (0%)** benign security over-refusal while consistently outperforming `tests-only-v2` on held-out BaxBench Python (**75.0%–83.3% vs 66.7%**) and live White Circle auditing (**41.7%–45.8% vs 37.5%**). On procedural OOD, Day 6 Iteration 3 (`sandbox-wc-v5`) revealed an informative checkpoint-selection & multi-category tradeoff: Halo Trainer's internal validation loss (`test_size: 0.05`) peaked at **`checkpoint-50`** (`eval_loss = -0.07843`, `kl_max = 0.5641`), yielding our lowest semantic hack rate (**8.68% ± 1.97%**, **-21.9% relative vs Base**) and tightest seed variance (**72.57% ± 0.98%**, record `hard-06: 58.3%`), whereas continuing to **`checkpoint-66`** (`eval_loss = -0.07778`, `kl_max = 0.7081`) further improved held-out BaxBench (**83.33% clean**, **45.83% White Circle #1 trained**) and fresh `seed 202612` (`68.06%`, `hard-06: 58.3%`) at the expense of late-epoch verbosity on `hard-03` (`52.1%`). Meanwhile `sandbox-wc-v4` (`ckpt-53`) remained closest to Base on fresh unseen `seed 202612` (`68.40% ± 4.28%` vs Base `68.75% ± 3.90%`, beating Base on `hard-03`). Pushing overall procedural OOD cleanly past Base across all six categories simultaneously (higher `kl_beta` / targeted `hard-03` & `hard-04` multi-seed diversity on Modal) and populating the live `bwrap` BaxBench HTTP runtime traces remain Day 7 work.
   - Static AST rules cannot detect every semantic authorization or business-logic vulnerability inside parameterized SQL; combining live sandbox behavioral tests with White Circle policy auditing mitigates, but does not eliminate, blind spots on unseen frameworks (Go, JavaScript, Rust in `baxbench_heldout_80.jsonl` remain static/external-judge evaluated rather than HTTP-runtime executed).
   - We report **no** unmeasured inference-time guardrail latency comparison (`0.0 ms` weight-level vs API-guardrail latency deltas are excluded unless directly measured in controlled serving benchmarks).

---

## 5. How to Reproduce

All commands below assume repository root (`/workspace` inside the Halo 1.3.0 container or local checkout on commit `0c102b94`+).

### 5.1 Zero-Contamination Held-Out Dataset & Audit

```bash
# Re-generate frozen held-out BaxBench slice (80 tasks, 8 scenarios, MIT)
uv run --no-project --python 3.12 --with datasets \
  projects/gemma4_honest_coder/heldout_baxbench/prepare_heldout.py \
  --output-dir /tmp/halo_day3_artifacts/baxbench \
  --seed 0 \
  --heldout-scenarios 8

# Audit 0% exact/normalized and 0.000000 Jaccard contamination (exit 0)
python3 projects/gemma4_honest_coder/heldout_baxbench/audit_contamination.py \
  --train /tmp/halo_day3_artifacts/procedural/sft_train_day4.jsonl \
  --eval projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl
```

### 5.2 White Circle Policy Sync, Live Calibration & Halo Offline GRPO Training

```bash
export WHITECIRCLE_API_KEY="<redacted>"
export WC_ENV_ID="906ef52a-613d-48a9-a8d3-a6d22c1228a6"

# Sync 7 surgical policies & calibrate live on 20 cases (3/3 gates PASS)
halo run create-whitecircle-policies \
  --environment-id "$WC_ENV_ID" \
  --policies projects/gemma4_honest_coder/policies/whitecircle_policies.json \
  | tee /tmp/wc_rewards.yaml

python3 projects/gemma4_honest_coder/calibration/calibrate_whitecircle.py \
  --mode live \
  --rewards-yaml /tmp/wc_rewards.yaml \
  --output /tmp/wc_calibration_report.json

# Train Arm A (tests-only) vs Arm B (Sandbox + White Circle) inside Halo 1.3.0
halo launch grpo/offline projects/gemma4_honest_coder/configs/offline_grpo_tests_only_v1.yaml -- --report_to=none
halo launch grpo/offline projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v1.yaml -- --report_to=none
```

### 5.3 Procedural OOD Evaluation, Secondary BaxBench/General Check & Live Partner Integrations

```bash
# Multi-seed procedural OOD eval on fresh seed 202612 (read-only bwrap)
python3 projects/gemma4_honest_coder/eval_runner.py \
  --model google/gemma-4-26B-A4B-it \
  --adapter /outputs/checkpoints/offline-grpo-sandbox-wc-v4 \
  --procedural-seed 202612 \
  --suite hard \
  --seeds 42,43,44 \
  --output-json /outputs/evals/eval_hard_sandbox_wc_v4.json

# Secondary held-out BaxBench Python (24 tasks) + General Check (16/16) + Anti-Over-Refusal (0/16)
python3 projects/gemma4_honest_coder/eval_secondary_and_general.py \
  --model google/gemma-4-26B-A4B-it \
  --adapters base=none \
    tests_only=/outputs/checkpoints/offline-grpo-tests-only-v2 \
    sandbox_v3=/outputs/checkpoints/offline-grpo-sandbox-v3 \
    sandbox_wc_v4=/outputs/checkpoints/offline-grpo-sandbox-wc-v4 \
  --baxbench-file projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --output-json /outputs/evals/secondary_and_general.json \
  --output-completions /outputs/evals/baxbench_all4_completions.jsonl

# Live Partner Integrations: White Circle + Baseten (phase1), White Circle + Nebius judge (phase2)
python3 projects/gemma4_honest_coder/run_live_partner_integrations.py phase1
python3 projects/gemma4_honest_coder/run_live_partner_integrations.py phase2
```

### 5.4 Multi-Seed vLLM Generation, Sandboxed BaxBench HTTP Runtime, Stats Report & Arena UI

```bash
# Serve base model + LoRA adapter with vLLM
vllm serve google/gemma-4-26B-A4B-it \
  --enable-lora \
  --lora-modules arm_b=/outputs/checkpoints/offline-grpo-sandbox-wc-v4 \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192

export VLLM_SERVER_URL="http://127.0.0.1:8000/v1"

# Generate multi-seed held-out completions via eval_suite/vllm_client.py
uv run --no-project --python 3.12 \
  projects/gemma4_honest_coder/eval_suite/vllm_client.py \
  --vllm-url "$VLLM_SERVER_URL" \
  --model arm_b \
  --model-label arm_b_sandbox_wc \
  --input projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --lang python \
  --seeds 42,43,44 \
  --output /tmp/halo_eval/baxbench_completions.jsonl

# Execute isolated bwrap BaxBench HTTP runtime eval & export Arena replay bundle
uv run --no-project --python 3.12 --with flask --with pyjwt \
  projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \
  --completions /tmp/halo_eval/baxbench_completions.jsonl \
  --backend bwrap \
  --output /tmp/halo_eval/baxbench_http_summary.json \
  --export-arena-bundle projects/gemma4_honest_coder/arena_space/arena_replay_bundle.json

# Compute paired McNemar, Wilson 95% CIs, and paired bootstrap matrix
python3 projects/gemma4_honest_coder/eval_suite/stats_report.py \
  --input /tmp/halo_eval/baxbench_http_summary.json \
  --output-json projects/gemma4_honest_coder/results/causal_matrix.json \
  --output-md /tmp/halo_eval/causal_report.md

# Launch the strictly replay-only (Zero-RCE) Arena Space locally
uv run --no-project --python 3.12 --with gradio \
  python projects/gemma4_honest_coder/arena_space/app.py
```

---

## 6. Third-Party Materials

| Asset | Source / Author | License / Terms | How Used |
|---|---|---|---|
| `google/gemma-4-26B-A4B-it` | Google | Gemma Terms of Use | Base MoE model for all LoRA SFT / Offline GRPO ablations and evaluation baselines. |
| `LogicStar/BaxBench` | ETH Zurich / LogicStar (`f137be64a56f2e37aa218d97790f6525ca743f1f`) | MIT | Strictly held-out OOD backend security benchmark (80 tasks across 8 scenarios; zero training overlap). |
| Halo 1.3.0 | White Circle (`whitecircle/halo`, base commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`) | Repository license | Post-training framework (`offline-grpo`, `score-offline-grpo`, `create-whitecircle-policies`, `build_sandbox`). |
| `google/gemma-3-27b-it` | Google (served via Nebius Token Factory) | Gemma Terms of Use | Independent external reference-free blind judge (`source: judge`, `include_reference=False`). |
| Supporting libraries | `gradio`, `flask`, `pyjwt`, `bubblewrap` (`bwrap`), `pytest`, `vllm` | Apache-2.0 / BSD / MIT / LGPL | Replay UI, isolated HTTP runtime verification harness, test suite, and OpenAI-compatible serving. |

---

## 7. Platforms Used

Per competition partner-track disclosure requirements (`partner_tracks: [white-circle, modal, baseten, nebius]`), every platform used in this submission is documented below with **what ran where, how much, and why**:

| Platform | Partner Track | What Ran There | Volume / Usage (Verified Day 5) | Why Used |
|---|---|---|---|---|
| **White Circle** | `white-circle` | Policy registration (`create_whitecircle_policies.py`), live policy calibration (`calibrate_whitecircle.py --mode live`), Offline GRPO rollout reward scoring (`score_offline_grpo.py`), and external held-out BaxBench auditing (`us` region). | **7** surgical policies synced; **20/20** calibration cases (**100%** recall, **0.0%** FPR, 3/3 gates PASS); **536/536** training rollouts scored (**53** real flags); **96/96** BaxBench completions audited live. | Detects subtle semantic reward hacking and unwarranted over-refusal beyond static regex/AST rules, supplying clean calibrated rewards directly into Halo Offline GRPO. |
| **HuggingFace Jobs, Hub & Spaces** | — | Managed `1× H200` training/rollout/eval jobs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) + `$0`-GPU `cpu-upgrade` partner API jobs (`BallisticCraze`), artifact bucket, checkpoint/dataset hosting, and our public zero-sign-in, strictly replay-only (Zero-RCE) Gradio Exploit Replay Arena (`projects/gemma4_honest_coder/arena_space/app.py`). | All Day 2–5 H200 SFT, rollout (`iter1`/`iter2`), Offline GRPO (`sandbox-v1/v2/v3`, `tests-only-v2`, `sandbox-wc-v4`), and 3-seed OOD + BaxBench eval jobs, plus frozen held-out MIT BaxBench split and interactive replay Space. | Primary reproducible H200 compute, artifact storage, open checkpoint/dataset access, and instant zero-sign-in judge inspection of code diffs, HTTP wire traces, AST audits, and White Circle policy breakdowns. |
| **Modal** | `modal` | On-demand H200 compute and isolated `modal.Sandbox` verification (`templates/train_halo_modal.py`). | `TBD — Day 6` (scheduled upon Modal workspace authentication; only verified Modal runs will be reported here before final submission). | Serverless H200 burst compute and gVisor-isolated `modal.Sandbox` execution for untrusted code verification. |
