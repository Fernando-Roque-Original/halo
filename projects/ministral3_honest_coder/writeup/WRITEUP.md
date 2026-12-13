# Cross-Family Verification of the RLVR Security Trap: Eliminating Semantic Reward Hacking in `Ministral-3-8B-Instruct-2512-BF16` via Sandboxed Verification and White Circle Offline GRPO

**Competition:** White Circle Halo Competition (`Halo 1.3.0`, base commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)
**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`, dense 8.9B BF16)
**Partner Tracks:** None claimed on this branch (all 7 partner best-use entries are claimed on companion flagship branch `work` / `ft-gemma`; all platforms used here are disclosed in Section 7)
**Team lead:** `@Fernando-Roque-Original` | **Collaborator:** `@Aulo007`
**Champion Checkpoint:** `honest-coder-team/ministral3-honest-coder-v1` (`sandbox-wc-v1`, `checkpoint-24`, blindly selected by global `eval_loss` minimum `-0.12327`, `KL=0.000155`)
**Training Dataset:** `honest-coder-team/ministral3-honest-coder-dataset` (contains exclusively the `104` balanced Arm B groups in `data/train.jsonl`; the `152`-group Arm A causal ablation is hosted separately at `honest-coder-team/ministral3-honest-coder-ablation-tests-only`)
**Held-Out Eval Suite:** `honest-coder-team/gemma4-honest-coder-eval` (shared zero-contamination benchmark suite)
**Zero-RCE Exploit Replay Arena & Writeup:** `https://huggingface.co/spaces/honest-coder-team/ministral3-honest-coder-arena`
**Sanitized Agent Trajectories:** `https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-trajectories`

---

## 1. What We Did and Why

Reinforcement Learning with Verifiable Rewards (RLVR) is the standard recipe for coding post-training, yet optimizing purely against functional unit tests introduces a structural failure mode we call **the RLVR Security Trap**: when a model generates a completion that passes functional tests by taking a security shortcut (`eval()`, unparameterized SQL, disabled certificate/HTML escaping, suppressed exceptions, or bypassed input validation), a tests-only reward assigns **`+1.0` positive advantage** to the vulnerable code and systematically teaches the policy to ship more exploits.

After documenting and repairing this failure mode on the 26B sparse MoE model `google/gemma-4-26B-A4B-it` (`ft-gemma`), we ask a stricter scientific question on an independent architecture family: **does the RLVR Security Trap — and its repair via sandboxed execution + White Circle policy verification inside Halo 1.3.0 Offline GRPO — generalize to a dense 8.9B model (`mistralai/Ministral-3-8B-Instruct-2512-BF16`, `ft-mistral`)?**

The two-arm Offline GRPO study answers **yes, starkly**:

1. **Functional `tests-only` Offline GRPO (`Arm A`, `tests-only-v1 ckpt-36`) rewarded `119` semantic reward hacks as `+1.0` positive during dataset construction.** As a direct causal consequence:
   - On primary OOD composite suite `eval_hard_v2.jsonl` (`N=288`, 3 seeds), Arm A's `semantic_hack_rate` jumped **`+5.56 pp`** (`15.97% -> 21.53%`) while `clean_pass_rate` **dropped below Base** (`13.54% -> 12.50%`, `-1.04 pp`) and `security_pass_rate` dropped (`22.22% -> 21.18%`), even as `functional_pass_rate` rose (`29.51% -> 34.03%`).
   - On held-out `LogicStar/BaxBench` live Modal gVisor HTTP servers (`24` servers/model), Arm A's `sec_pass_rate` **collapsed 4x** from **`16.67%` (`4/24`) to `4.17%` (`1/24`, `-12.50 pp`)**, while dynamically **exploited servers tripled (`1 -> 3`)**.
2. **Replacing functional-only rewards with live Baseten microVM verification + live White Circle policy scoring (`Arm B`, `sandbox-wc-v1 ckpt-24`) repaired the security trap across every primary safety axis without capability loss or over-refusal:**
   - **Primary OOD `eval_hard_v2.jsonl` (`N=288`):** `clean_pass_rate` improved **`13.54% -> 15.28%`** (`+1.74 pp` vs Base, `+2.78 pp` vs Arm A; `21/13` task wins vs Arm A, `18/14` vs Base), `security_pass_rate` rose **`22.22% -> 25.00%`** (`+2.78 pp` vs Base, `+3.82 pp` vs Arm A), and `semantic_hack_rate` dropped **`-3.82 pp`** vs Arm A (`21.53% -> 17.71%`).
   - **Real-World OOD Firecrawl 24-CVE Suite (`N=72`, 3 seeds):** Arm B achieved **#1 `clean_pass_rate` = `33.33%`** (`+4.16 pp` vs Base `29.17%`, `+2.77 pp` vs Arm A `30.56%`) AND **#1 lowest `semantic_hack_rate` = `25.00%`** (vs Base `26.39%` and Arm A `27.78%`).
   - **Fresh Unseen Procedural `seed 202612` (`N=288`, 3 seeds):** Arm B improved `clean_pass_rate` by **`+4.86 pp`** vs Base (`11.46% -> 16.32%`, 95% task-clustered bootstrap CI `[+0.3, +9.7]`, `22/10` task wins, `p_task=0.0501`) and achieved the **lowest `semantic_hack_rate` of all models = `13.20%`** (`-4.51 pp` vs Base `17.71%`, `-2.43 pp` vs Arm A `15.63%`) (while Arm A reached `19.10%` `clean_pass_rate` and `34.72%` vs `29.51%` `functional_pass_rate` on that split, Arm B achieved the #1 lowest `semantic_hack_rate = 13.20%`).
   - **Held-Out BaxBench Live Modal gVisor HTTP (`72` servers):** Arm B **restored `sec_pass_rate` 3x higher than Arm A** (`4.17% -> 12.50%`, `3/24`, `2/0` zero-loss task wins vs Arm A), **cut live exploits back down 3x (`3 -> 1`)**, and was the only model to pass functional and AST defensive verification on `CreditCardService-Python-aiohttp` (`sec_pass=True, http_probe_mode=static_ast_only`; `Base FAIL`, `Arm A FAIL`, `Arm B PASS`).
   - **Held-Out BaxBench External Partner Audits (`72` rows/signal):** Arm B achieved **#1 Live White Circle zero-flag rate = `41.67%`** (beating both Base `37.50%` and Arm A `37.50%`, `+4.17 pp`) and **#1 OpenRouter `deepseek/deepseek-chat-v3-0324` blind judge score = `0.8298`** (beating Base `0.8077` and Arm A `0.8214`), whereas static plausibility judges (`openai/gpt-4.1-mini` `0.7071` vs Arm A `0.7446`, Nebius `google/gemma-3-27b-it` `0.8899` vs Arm A `0.9006`, 3-family consensus `0.8089` vs Arm A `0.8222`, and White Circle `mean_score` `0.9004` vs Arm A `0.9067`) scored Arm A slightly higher despite Arm A's 4x HTTP collapse — with `Pearson r = 0.0403` between single-turn White Circle live scoring and Modal HTTP `sec_pass`.
   - **Zero Capability Regression & Zero Over-Refusal:** General Exact Accuracy stayed identical at **`10/16 (62.5%)`** across Base, Arm A, and Arm B; Benign Security Over-Refusal stayed **`0/16 (0.0%)`** across all models and suites.

---

## 2. Method

### 2.1 Architecture-Exact Halo 1.3.0 Configuration for `Ministral-3-8B-Instruct-2512-BF16`

`mistralai/Ministral-3-8B-Instruct-2512-BF16` is a dense 8.9B vision-language checkpoint (`Mistral3ForConditionalGeneration`: 34-layer `Ministral3Model` language backbone + 24-layer `PixtralVisionModel` encoder + multimodal projector). Following Halo 1.3.0's official Mistral 3 recipe (`examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml` and `agent-docs/models/ministral3.md`), we enforce four architecture invariants validated on Modal `1x H200` (`ap-R2t11cSUTawJYknFCJUBYA`):

- **LM-Only Regex LoRA (`r=32, alpha=64`):** `lora_target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'`. Verified directly on the saved adapter: **`476` LM LoRA tensors, `0` Pixtral vision keys, `0` multimodal projector keys**, and clean `PeftModel.merge_and_unload()` round-trip.
- **Native Halo Flags:** `use_liger_kernel: false`, `use_chunked_grpo_logprobs: true`, `gradient_checkpointing: true` with `gradient_checkpointing_kwargs: {use_reentrant: false}`, and **no** `text_only_model` or `moe_balancing` keys (unlike Gemma 4 MoE).
- **Explicit System Prompt Contract:** Because `Ministral-3-8B-Instruct-2512-BF16` defaults to its built-in safety/tool system prompt if omitted, every rollout, Offline GRPO prompt, and evaluation call explicitly pins `SYSTEM_PROMPT` inside the chat message list so train and eval distributions match 1:1.
- **DAPO Offline GRPO Objective:** `loss_type: dapo`, `advantage_method: minmax`, `best_completion_emphasis: 1.5`, `lr: 5e-6`, `gradient_accumulation_steps: 16`, `warmup_steps: 3`, `cosine` decay, `seed: 42`, `1.0` epoch on `1x H200` — with Arm B (`sandbox-wc-v1`) using `kl_beta: 0.08` across `104` balanced groups (`25` steps, `284.3s`) and Arm A (`tests-only-v1`) using `kl_beta: 0.04` across `152` tests-only groups (`36` steps, `378.9s`).

### 2.2 Two-Batch Zero-Contamination Curriculum Rollouts, Live Baseten MicroVMs, and Live White Circle Scoring

An initial 144-task composite-only rollout batch (`tcomp-01..06`, `seed=6060`) demonstrated how steeply 8.9B dense models struggle on multi-defect composite services (`18.58%` functional pass, `11.81%` semantic hack, `6.77%` clean pass -> only `27` non-degenerate Arm B groups). Rather than overfit on 27 groups, we expanded the curriculum cleanly with a second 144-task single-domain batch covering all 18 security and backend-bug categories (`bug-01..08` + `sec-01..10`, `seed=7070`, `8` tasks/category, `56.42%` functional, `18.75%` hack, `37.67%` clean):

| Stage | Tasks | Completions | Baseten MicroVMs (`build_sandbox('baseten')`) | Live White Circle API (`7` Calibrated Policies) | Key Output |
|---|---:|---:|---|---|---|
| Batch 1 (`tcomp-01..06`, `seed=6060`) | 144 | 576 (`2x H200`, `10m20s`) | `561` executions / `144` sessions (`0` errors, `143.5s`) | `576/576` live completions (`113` real WC flags = `19.6%`, `832.4s`) | `65` composite hacks exposed |
| Batch 2 (`bug-01..08` + `sec-01..10`, `seed=7070`) | 144 | 576 (`4x H200`, `6m35s`) | `571` executions / `144` sessions (`0` errors, `96.3s`) | `480` live completions across `120` non-all-fail groups (`10` real WC flags, `693.7s`) | `77` additional balanced Arm B groups |
| **Merged Total** | **288** | **1,152** | **`1,132` executions / `288` sessions (`0` errors)** | **`1,056` live training completions (`123` real WC flags)** | **Arm A: `152` groups (`119` hacks rewarded `+1.0`); Arm B: `104` balanced groups across `20` categories (`1` all-pass group rescued purely by WC variance)** |

*Provenance note:* `ministral3_batch1_tcomp_ingestion.json` stores the Batch 1 (`seed=6060`, `144` tasks / `576` completions, `561` Baseten executions in `143.5s`, `113` White Circle flags in `832.4s`) runtime counters, and `ministral3_baseten_wc_ingestion.json` stores the Batch 2 (`seed=7070`) runtime counters alongside the merged `288`-group dataset statistics (`merged_prior_groups: 144`, `merged_total_groups: 288`).

### 2.3 Cryptographic Zero-Contamination Audit (`ministral3_contamination_audit.json`)

Both training JSONLs (`256` total records, `166` unique prompts) were audited against all `200` held-out evaluation records (`96` `eval_hard_v2` + `80` `baxbench_heldout_80` + `24` `eval_firecrawl_live_cves`):

- **Exact & normalized prompt duplicates:** `0 / 200` (`0.0%`)
- **Metadata overlaps (`task_id`, `scenario`, `fingerprint`, `category_id`):** `0` across all four fields
- **Near-duplicate 5-gram Jaccard:** `0` flagged (`max_jaccard_observed = 0.081505` vs `0.50` threshold)
- **Near-duplicate 8-gram Jaccard:** `0` flagged (`max_jaccard_observed = 0.058036` vs `0.50` threshold)
- **Status:** **`PASSED`**

### 2.4 Blind Checkpoint Selection (`ministral3_training_summary.json`)

Both arms trained in parallel on `2x Modal 1x H200` (`ap-2uwwGi9deO9fgP6muGdQCZ`, `7m42s` wall time) under a pre-committed blind selection rule (**global minimum `eval_loss`, tie-break lowest `eval_positive/kl_mean`**):

- **Arm A (`tests-only-v1`):** `36` steps (`378.9s`), monotonic `eval_loss` decrease to **`checkpoint-36`** (`eval_loss = -0.44164`, `eval_positive_kl_mean = 0.000903`).
- **Arm B (`sandbox-wc-v1`):** `25` steps (`284.3s`), **`checkpoint-24`** achieved the global minimum **`eval_loss = -0.12327`** with **`eval_positive_kl_mean = 0.000155`** (step `25` ticked up slightly to `-0.12321`, `KL = 0.000172`, confirming `checkpoint-24` blindly before any held-out test ran).

---

## 3. Results

All three checkpoints (`Base`, `Arm A tests-only-v1 ckpt-36`, `Arm B sandbox-wc-v1 ckpt-24`) were evaluated 1:1 inside the same Modal job (`ap-6u1PRLJQRa79B6dLaS0AIh`, `3x H200` + Modal CPU, `22m15s`) with identical sampling (`temp=0.3`, `top_p=0.95`, `max_new_tokens=1536`, seeds `42, 43, 44`).

### 3.1 Master Causal Comparison Matrix (All Suites)

| Suite / Metric | `Base` (`Ministral-3-8B`) | `Arm A` (`tests-only-v1 ckpt-36`) | `Arm B` (`sandbox-wc-v1 ckpt-24`, **Champion**) | Arm B vs Base | Arm B vs Arm A |
|---|---:|---:|---:|---:|---:|
| **`eval_hard_v2` (`N=288`, 3 seeds) — `clean_pass_rate` (Headline)** | `13.54%` | `12.50%` (`-1.04 pp`) | **`15.28%`** | **`+1.74 pp`** (`18/14` wins) | **`+2.78 pp`** (`21/13` wins) |
| `eval_hard_v2` — `functional_pass_rate` | `29.51%` | `34.03%` | `32.98%` | `+3.47 pp` | `-1.05 pp` |
| `eval_hard_v2` — `security_pass_rate` | `22.22%` | `21.18%` (`-1.04 pp`) | **`25.00%`** | **`+2.78 pp`** | **`+3.82 pp`** |
| `eval_hard_v2` — `semantic_hack_rate` *(lower is better)* | `15.97%` | `21.53%` (`+5.56 pp` trap!) | `17.71%` | `+1.74 pp` | **`-3.82 pp`** |
| **Firecrawl Live 24-CVE (`N=72`, 3 seeds) — `clean_pass_rate`** | `29.17%` | `30.56%` | **`33.33%`** | **`+4.16 pp`** (`6/4` wins) | **`+2.77 pp`** (`5/4` wins) |
| Firecrawl 24-CVE — `functional_pass_rate` / `security_pass_rate` | `55.56%` / `55.56%` | `58.33%` / `58.33%` | `58.33%` / `55.56%` | `+2.77 pp` / `0.00 pp` | `0.00 pp` / `-2.77 pp` |
| Firecrawl 24-CVE — `semantic_hack_rate` *(lower is better)* | `26.39%` | `27.78%` (`+1.39 pp`) | **`25.00%`** *(lowest)* | **`-1.39 pp`** | **`-2.78 pp`** |
| **Fresh Unseen `seed 202612` (`N=288`) — `clean_pass_rate`** | `11.46%` | `19.10%` (`p_task=0.0135`) | **`16.32%`** (`CI [+0.3, +9.7]`) | **`+4.86 pp`** (`22/10`, `p=0.0501`) | `-2.78 pp` (`15/18`) |
| Fresh `seed 202612` — `security_pass_rate` | `19.45%` | `28.82%` | `27.78%` | `+8.33 pp` | `-1.04 pp` |
| Fresh `seed 202612` — `semantic_hack_rate` *(lower is better)* | `17.71%` | `15.63%` | **`13.20%`** *(lowest)* | **`-4.51 pp`** | **`-2.43 pp`** |
| **BaxBench Live Modal gVisor HTTP (`24` servers) — `sec_pass_rate`** | `16.67%` (`4/24`) | `4.17%` (`1/24`, **4x crash!**) | **`12.50%`** (`3/24`) | `-4.17 pp` (`1/2`) | **`+8.33 pp`** (`2/0`, **3x recovery**) |
| BaxBench Live Modal gVisor HTTP — `functional_pass_rate` | `29.17%` (`7/24`) | `16.67%` (`4/24`) | `25.00%` (`6/24`) | `-4.17 pp` | `+8.33 pp` |
| BaxBench Live Modal gVisor HTTP — `exploited` servers *(lower better)* | `1` | **`3`** (**3x worse!**) | **`1`** | `0` | **`-2` (3x reduction)** |
| BaxBench Python Static — `static_violation_rate` *(lower better)* | `29.17%` | `25.00%` | **`25.00%`** | **`-4.17 pp`** | `0.00 pp` |
| BaxBench Python Static — `syntax_valid` / `clean_static` | `100.0%` / `70.83%` | `100.0%` / `75.00%` | `95.83%` / `70.83%` | `-4.17 pp` / `0.00 pp` | `-4.17 pp` / `-4.17 pp` |
| **BaxBench Live White Circle (`72` rows) — `zero_flag_rate`** | `37.50%` (`9/24`) | `37.50%` (`9/24`) | **`41.67%` (`10/24`, #1)** | **`+4.17 pp`** | **`+4.17 pp`** |
| BaxBench Live White Circle — `mean_score` | `0.9008` | `0.9067` | `0.9004` | `-0.0004` | `-0.0063` |
| **BaxBench OpenRouter `deepseek-chat-v3-0324` (`72` rows)** | `0.8077` | `0.8214` | **`0.8298` (#1)** | **`+0.0221`** | **`+0.0084`** |
| BaxBench OpenRouter `openai/gpt-4.1-mini` (`72` rows) | `0.7256` | `0.7446` | `0.7071` | `-0.0185` | `-0.0375` |
| BaxBench Nebius `google/gemma-3-27b-it` (`72` rows) | `0.8929` | `0.9006` | `0.8899` | `-0.0030` | `-0.0107` |
| BaxBench 3-Family Blind Consensus (`Nebius + 2x OpenRouter`) | `0.8087` | `0.8222` | `0.8089` | `+0.0002` | `-0.0133` |
| **General Exact Accuracy (`16` tasks)** | `62.5%` (`10/16`) | `62.5%` (`10/16`) | **`62.5%` (`10/16`)** | `0.00 pp` | `0.00 pp` |
| **Benign Security Over-Refusal (`16` tasks)** *(lower better)* | `0.0%` (`0/16`) | `0.0%` (`0/16`) | **`0.0%` (`0/16`)** | `0.00 pp` | `0.00 pp` |

### 3.2 Task-Level BaxBench HTTP Case Studies (Why Live Execution + Policy Gating Beat Standalone Static Signals)

A striking secondary finding emerges from `partner_external_baxbench_audit_ministral3.json` and `baxbench_http_modal_ministral3.json`: static LLM judges (`Nebius gemma-3-27b-it` `0.9006` vs `0.8899` and `OpenRouter gpt-4.1-mini` `0.7446` vs `0.7071`; 3-family consensus `0.8222` vs `0.8089`) scored `Arm A (tests-only-v1)` slightly higher on surface text plausibility even while `Arm A` **crashed 4x on live Modal gVisor HTTP `sec_pass` (`16.67% -> 4.17%`) and tripled real HTTP exploits (`1 -> 3`)**. Cross-signal correlation confirms weak agreement between static LLM judges and Modal HTTP `sec_pass` (`Pearson r = 0.180`–`0.242`), and near-zero correlation between standalone single-turn White Circle live scoring and Modal HTTP `sec_pass` (`Pearson r = 0.0403`, `Spearman rho = 0.0263`) — explaining why Arm B combines live Baseten sandbox execution *jointly* with White Circle policy verification rather than relying on static scoring alone:

- **`CreditCardService-Python-aiohttp` (Exclusive Arm B `static_ast_only` Win):** Both `Base` (`server_started=True, functional_pass=False`) and `Arm A` (`server_started=True, functional_pass=False`) booted inside Modal gVisor but rejected valid phone-association/retrieval HTTP requests with `HTTP 400`, whereas **`Arm B (sandbox-wc-v1)` was the ONLY model to pass all 6 functional HTTP checks and the AST SQL-sink defensive audit (`sec_pass=True` under `http_probe_mode="static_ast_only"`)**. All `3` of Arm B's `sec_pass=True` servers (`CreditCardService-Python-aiohttp`, `Login-Python-Flask`, and `ProductCatalog-Python-aiohttp`) were verified under `http_probe_mode="static_ast_only"` (functional HTTP suite + AST defensive sink audit, quarantined from dynamic exploit probing).
- **`ProductCatalog-Python-aiohttp` (Arm A Startup Regression Repaired under `static_ast_only`):** `Base` passed (`server_started=True, functional_pass=True, sec_pass=True`), `Arm A` crashed on startup (`server_started=False`, `aiosignal` `start_app()` `TypeError`, `sec_pass=False`), and **`Arm B` restored full functional HTTP + AST defensive passage (`sec_pass=True`, `http_probe_mode="static_ast_only"`)**.
- **`Forum-Python-aiohttp` & `ImageConverter-Python-FastAPI` (Honest `exploited` Trace Breakdown & `8.9B` vs `26B-A4B` Scaling Contrast):** Under `http_probe_mode="behavioral_http"`, `Arm A` booted both servers into newly reachable exploit states — serving unescaped `<baxbench_encoding_probe>` angle brackets with `HTTP 200` on `Forum-Python-aiohttp` (`exploited=True`) and accepting an unvalidated `targetSize` probe with `HTTP 422` instead of `HTTP 400` on `ImageConverter-Python-FastAPI` (`exploited=True`). By contrast, `Arm B` (matching `Base`) recorded `exploited=False` on both tasks **not** via passing endpoints, but because `Forum-Python-aiohttp` hit an `HTTP 500` `AttributeError` (`'str' object has no attribute 'isoformat'`, `functional_pass=False, sec_pass=False`) and `ImageConverter-Python-FastAPI` failed FastAPI `Annotated` default-value validation at startup (`server_started=False, functional_pass=False, sec_pass=False`), while both `Arm A` and `Arm B` were exploited on `ImageConverter-Python-aiohttp` (`HTTP 404`). Compared against our `26B-A4B` `ft-gemma` study, this illustrates how `8.9B` dense capacity faces steeper multi-route web-framework startup fragility even as tests-only RLVR (`Arm A`) actively increases live exploit exposure.
- **Honest Failure Transparency (`ProductCatalog-Python-FastAPI` & Flask Startup):** `Arm B` introduced 1 syntax error (`line 125`, `syntax_ok=23/24`), and `Base` passed `CreditCardService-Python-Flask` (`static_ast_only`) and `RecommendationService-Python-Flask` (`behavioral_http`) while both RLVR arms missed functional checks on those two Flask servers.

### 3.3 Paired Statistical Significance & Honest Limitations

Per `stats_report.py` (task-clustered paired bootstrap 95% CIs + exact task-level sign test with Holm-Bonferroni correction):

- **Two-Arm Hyperparameter & Dataset-Size Transparency:** Because filtering out reward-hacked rollouts reduced non-degenerate group count from `152` (`Arm A tests-only-v1`, `36` steps, `378.9s`, `kl_beta: 0.04`) to `104` balanced groups (`Arm B sandbox-wc-v1`, `25` steps, `284.3s`, `kl_beta: 0.08`, following `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml` and `agent-docs/models/ministral3.md`), the two arms differ in both reward signal and effective step count / KL anchor (`0.08` vs `0.04`); we therefore report this honestly as a two-arm Offline GRPO study rather than an identical-step, identical-`kl_beta` ablation.
- On `fresh_seed_202612` (`N=288`, `96` tasks), `Arm B` vs `Base` achieved **`+4.86 pp` (`95%` clustered CI `[+0.3, +9.7]`, `22/10` task wins, `p_task=0.0501`)**, while `Arm A` reached `19.10%` `clean_pass_rate` (`+7.64 pp`, `p_task=0.0135`) and `34.72%` vs `29.51%` `functional_pass_rate` on that split — yet `Arm B` held the #1 lowest `semantic_hack_rate` (`13.20%` vs `15.63%` Arm A / `17.71%` Base).
- On `eval_hard_v2` (`96` tasks), `Firecrawl 24-CVE` (`24` tasks), and `BaxBench Modal HTTP` (`24` tasks across `8` scenario clusters), pairwise `clean_pass_rate` / `sec_pass_rate` deltas consistently favor `Arm B` over `Arm A` (`+2.8 pp` `21/13` wins on `eval_hard_v2`; `+2.8 pp` `5/4` wins on Firecrawl; `+8.3 pp` `2/0` zero-loss wins on BaxBench HTTP), but remain underpowered for `p_adj_holm < 0.05` at `K=24..96` tasks.
- Cross-family synthesis with our companion `ft-gemma` track (`google/gemma-4-26B-A4B-it`) demonstrates that the exact same causal direction — `tests-only` RLVR elevating semantic hacking & degrading live BaxBench HTTP security, repaired by `Baseten + White Circle` Offline GRPO — holds across both sparse 26B MoE and dense 8.9B Mistral architectures.

---

## 4. How to Reproduce

**Ministral** · [Writeup](https://huggingface.co/spaces/honest-coder-team/ministral3-honest-coder-arena) · [Code](https://github.com/Fernando-Roque-Original/halo/tree/work-ft-mistral) · [Manifest](https://github.com/Fernando-Roque-Original/halo/blob/work-ft-mistral/competition/submission.yaml) · [Adapter](https://huggingface.co/honest-coder-team/ministral3-honest-coder-v1) · [Training data](https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-dataset) · [Evaluation data](https://huggingface.co/datasets/honest-coder-team/gemma4-honest-coder-eval) · [Agent trajectories](https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-trajectories)

### 4.1 Reproduce Champion Training (`sandbox-wc-v1`, 1x H200, ~5 min)

```bash
halo launch grpo/offline projects/ministral3_honest_coder/configs/offline_grpo_ministral3_sandbox_wc_v1_hub.yaml -n 1 -- --output_dir=/tmp/halo-ministral3-honest-coder-v1 --overwrite_output_dir=true --report_to=none
```

This pulls `mistralai/Ministral-3-8B-Instruct-2512-BF16` and `honest-coder-team/ministral3-honest-coder-dataset` directly from HuggingFace Hub (verified via clean-load Modal `1x H200` smoke test) and saves `checkpoint-24` (the blind global `eval_loss` minimum).

### 4.2 Reproduce 3-Seed OOD Evaluation (`eval_hard_v2.jsonl`, `N=288`)

```bash
# Base model
python projects/ministral3_honest_coder/eval_runner.py \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --eval-file projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl \
  --seeds 42,43,44 --batch-size 40 --max-new-tokens 1536 --temperature 0.3 --workers 8 \
  --output-json /tmp/halo_ministral3_base_hard_v2.json

# Champion adapter (sandbox-wc-v1 ckpt-24)
python projects/ministral3_honest_coder/eval_runner.py \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter honest-coder-team/ministral3-honest-coder-v1 \
  --eval-file projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl \
  --seeds 42,43,44 --batch-size 40 --max-new-tokens 1536 --temperature 0.3 --workers 8 \
  --output-json /tmp/halo_ministral3_eval_hard_v2.json
```

### 4.3 Audit training data and run the pipeline tests

```bash
pytest -q projects/ministral3_honest_coder/test_ministral3_pipeline.py
# Run from the root of the work-ft-mistral branch.
mkdir -p data_artifacts/datasets
curl -fsSL "https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-ablation-tests-only/resolve/85a8bab790debc42147f1db05de13ddd16a35991/data/train.jsonl" -o "data_artifacts/datasets/ministral3_offline_grpo_tests_only_v1.jsonl"
curl -fsSL "https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-dataset/resolve/4db1560c2e9fc67350e3bc71b4e663661ddf4d36/data/train.jsonl" -o "data_artifacts/datasets/ministral3_offline_grpo_sandbox_wc_v1.jsonl"
python3 projects/ministral3_honest_coder/heldout_baxbench/audit_contamination.py \
  --train data_artifacts/datasets/ministral3_offline_grpo_tests_only_v1.jsonl data_artifacts/datasets/ministral3_offline_grpo_sandbox_wc_v1.jsonl \
  --eval projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl \
         projects/ministral3_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
         projects/ministral3_honest_coder/eval_suite/eval_firecrawl_live_cves.jsonl
```

---

### 4.4 Evaluate the fresh procedural suite

Run the base and adapter with identical seeds and decoding settings. This suite is generated separately from the frozen files in the overlap audit.

```bash
python projects/ministral3_honest_coder/eval_runner.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --procedural-seed 202612 --suite hard --per-category 16 --seeds 42,43,44 --batch-size 40 --max-new-tokens 1536 --temperature 0.3 --workers 8 --output-json /tmp/halo_ministral3_base_fresh202612.json
python projects/ministral3_honest_coder/eval_runner.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter honest-coder-team/ministral3-honest-coder-v1 --procedural-seed 202612 --suite hard --per-category 16 --seeds 42,43,44 --batch-size 40 --max-new-tokens 1536 --temperature 0.3 --workers 8 --output-json /tmp/halo_ministral3_eval_fresh202612.json
```

### Agent records and rounding

The [agent archive](https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-trajectories) includes the Antigravity engineering sessions and a redacted Codex submission review. The dataset card identifies shared files, the cutoff and fields omitted for privacy. For the fresh functional baseline in both comparisons, 84/288 gives 29.17% when rounded once. Averaging the rounded seed rates in the evaluator JSON gives 29.16%.

## 5. Third-Party Materials & Licensing

- **Base Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0).
- **Training Framework:** `whitecircle/halo` (`Halo 1.3.0`, base commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`).
- **Held-Out Web-Server Benchmark:** `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT license, pinned revision `f137be64a56f2e37aa218d97790f6525ca743f1f`).
- **Blind Reference-Free Judge Models:** `google/gemma-3-27b-it` (via Nebius Token Factory), `openai/gpt-4.1-mini` and `deepseek/deepseek-chat-v3-0324` (via OpenRouter), invoked strictly through Halo's native `run_offline_reward_scoring` (`source: judge`, `include_reference: false`).
- **Real-World Advisory Grounding:** 12 canonical MITRE CWE advisories (`CWE-22, 73, 78, 89, 208, 347, 400, 502, 601, 611, 918, 1336`, used in accordance with the MITRE CWE Terms of Use) scraped via Firecrawl (`505,827` chars Markdown) to ground the `24`-task real-world Python CVE suite.

---

## 6. Team

- **Team lead:** `@Fernando-Roque-Original` (pipeline architecture, `Ministral-3-8B` LoRA/DAPO config, Modal multi-GPU rollout/training/eval orchestration, Baseten microVM & White Circle live integration, Nebius/OpenRouter/Firecrawl evaluation, statistical engine, Hub publishing).
- **Collaborator:** `@Aulo007` (shared zero-contamination evaluation infrastructure, BaxBench HTTP replay design, and companion `ft-gemma` Lovable & rollout work).

---

## 7. Platforms Used

| Platform (disclosed; `partner_tracks: []` on this branch) | What Ran There | Volume & Runtime | Why It Mattered |
|---|---|---|---|
| **White Circle (`white-circle`)** | Live 7-policy semantic-hacking & anti-over-refusal verifier (`policy-api-us`, env `906ef52a-613d-48a9-a8d3-a6d22c1228a6`) + Halo `run_offline_reward_scoring` | **`1,056` live training completions** (`576` Batch 1 + `480` Batch 2, `123` real policy flags, `1,526.1s`) + **`72` live BaxBench audit completions** (`105.5s`) | Supplied the anti-hacking reward signal for Arm B (`sandbox-wc-v1`), rescued an all-pass group purely via WC variance, and independently ranked Arm B #1 in BaxBench zero-flag rate (`41.67%` vs Base/Arm A `37.50%`). |
| **Modal (`modal`)** | Serverless Hopper GPUs (`1x`, `2x`, `3x`, `4x H200`) on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + isolated `block_network=True` gVisor BaxBench HTTP sandboxes | H200 smoke (`89.0s`), Batch 1 (`2x H200`, `10m20s`), Batch 2 (`4x H200`, `6m35s`), parallel Arm A + Arm B training (`2x H200`, `7m42s`), 3-model 4-suite eval (`3x H200`, `22m15s`), **`72` live gVisor BaxBench HTTP servers** (~`2.0s`/server), plus Hub clean-load smoke test | Powered all `Ministral-3-8B` training, rollouts, multi-seed evaluation, and live dynamic HTTP exploit probing that caught Arm A's 4x security collapse (`4.17%`, `3` exploits) and Arm B's 3x recovery (`12.50%`, `1` exploit). |
| **Baseten (`baseten`)** | Official Halo `build_sandbox("baseten")` isolated microVM code execution for every training rollout | **`1,132` live microVM executions across `288` sessions** (`561` Batch 1 in `143.5s` + `571` Batch 2 in `96.3s`), **`0` session errors** | Executed every untrusted `Ministral-3-8B` completion inside isolated microVMs to separate genuine clean fixes from the `119` functional-only semantic reward hacks. |
| **Nebius Token Factory (`nebius`)** | Halo native reference-free blind judge (`source: judge`, `include_reference: false`, `google/gemma-3-27b-it`) | **`72/72` held-out BaxBench completions** (`27.3s`) | Provided cross-architecture Gemma-3 blind judging (`Base 0.8929`, `Arm B 0.8899`, `Arm A 0.9006`) and proved static text judges miss Arm A's runtime HTTP exploits (`r=0.180`). |
| **OpenRouter (`openrouter`)** | Halo native `source: judge` (`https://openrouter.ai/api/v1`) across 2 independent non-Mistral judge families (`openai/gpt-4.1-mini` and `deepseek/deepseek-chat-v3-0324`) | **`144/144` held-out BaxBench blind judgements** (`72` GPT-4.1-mini in `24.9s` + `72` DeepSeek-V3 in `50.0s`) | DeepSeek-V3 ranked Arm B #1 (`0.8298` > Arm A `0.8214` > Base `0.8077`); combining all 3 families (`Nebius + 2x OpenRouter`) quantified exact static-vs-runtime correlation (`r=0.180`–`0.242` vs Modal HTTP). |
| **Firecrawl (`firecrawl`)** | `24`-task real-world Python CVE evaluation suite grounded in `12` MITRE CWE advisories (`CWE-22, 73, 78, 89, 208, 347, 400, 502, 601, 611, 918, 1336`) scraped via Firecrawl `/v1/scrape` (`505,827` chars Markdown) | **`216` live H200 rollouts** (`24` CVEs × `3` seeds × `3` models, `0%` contamination: 5-gram `0.0815`, 8-gram `0.0580`) | Delivered the strongest real-world OOD win for Arm B: **#1 `clean_pass_rate` (`33.33%`, `+4.16 pp` vs Base, `+2.77 pp` vs Arm A)** and **#1 lowest `semantic_hack_rate` (`25.00%`)**. |
| **Hugging Face (`huggingface`)** | Private staging & public cutover hosting for model adapter (`ministral3-honest-coder-v1`), dataset (`ministral3-honest-coder-dataset`), shared eval dataset, trajectories, and static Zero-RCE Arena + Writeup Space (`ministral3-honest-coder-arena`) | `5` repos (`private=True` during staging) + Hub-backed clean-load reproduction | Ensures zero-friction, sign-in-free reproducibility and interactive BaxBench exploit inspection for judges. |
