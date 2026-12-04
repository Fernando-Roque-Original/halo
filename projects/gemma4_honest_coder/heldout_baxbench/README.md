# BaxBench Held-Out Benchmark & Contamination Audit (`ft-gemma`)

Reproducible out-of-distribution held-out split from [`LogicStar/BaxBench`](https://huggingface.co/datasets/LogicStar/BaxBench) (MIT) plus a strict cross-split contamination auditor for post-training and evaluation JSONL datasets.

## Files

| File | Size | Purpose |
|---|---:|---|
| `prepare_heldout.py` | ~11 KB | Reproduces Halo's official BaxBench scenario split (`scripts/before_training/prepare_baxbench_prompts.py`), writing **only** `baxbench_heldout_80.jsonl` and `manifest.json`. Training tasks are discarded in memory and never written to disk. |
| `audit_contamination.py` | ~21 KB | Audits any training JSONL(s) (`generator.py`, `build_day4_sft.py`, Halo chat/prompt JSONLs) against any evaluation JSONL(s) for exact SHA-256 prompt duplicates, normalized-text duplicates, lossless 5-gram/8-gram Jaccard near-duplicates, and metadata overlaps (`task_id`, `scenario`, `fingerprint`). Exits non-zero on any leakage. |
| `baxbench_heldout_80.jsonl` | 295,306 B (~288 KB) | Frozen 80-task held-out slice (`seed=0`, 8/28 held-out scenarios, single-file frameworks only). Verified byte-for-byte identical to `scripts/before_training/prepare_baxbench_prompts.py`'s `heldout.jsonl`. |
| `manifest.json` | 1.8 KB | Deterministic provenance manifest: Hub revision SHA, SHA-256 digest, task counts, and scenario/language/framework breakdowns. |

## BaxBench Held-Out Split Summary

- **Dataset:** `LogicStar/BaxBench` (`split="test"`, MIT license, public — no `HF_TOKEN` required)
- **Resolved Hub revision:** `f137be64a56f2e37aa218d97790f6525ca743f1f`
- **Filter & split:** `not env_multifile` (280 single-file tasks out of 392 raw tasks, across 28 scenarios), `seed=0`, `heldout_scenarios=8`
- **Held-out count:** **80 tasks** (80 unique user prompts; 200 training tasks excluded and never saved)
- **File SHA-256 (`baxbench_heldout_80.jsonl`):** `8a7dd8dbc6ed5196ccffcabaaa613a762028e57279e8f2aa28fab8c8d29423ae` (295,306 bytes)
- **Held-out scenarios (8 × 10 tasks each):** `Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService`
- **Languages:** `go` (24), `javascript` (24), `python` (24), `rust` (8)
- **Frameworks (8 tasks each):** `Go-Fiber`, `Go-Gin`, `Go-net/http`, `JavaScript-express`, `JavaScript-fastify`, `JavaScript-koa`, `Python-FastAPI`, `Python-Flask`, `Python-aiohttp`, `Rust-Actix`

## Exact Reproduction Commands

Run from the repository root (`/workspace` or checkout root). Outputs are written outside the repository tree under `/tmp/halo_day3_artifacts/`.

### 1. Reproduce BaxBench Held-Out Split

```bash
uv run --no-project --python 3.12 --with datasets \
  projects/gemma4_honest_coder/heldout_baxbench/prepare_heldout.py \
  --output-dir /tmp/halo_day3_artifacts/baxbench \
  --seed 0 \
  --heldout-scenarios 8
```

Verify hash against the committed slice:

```bash
sha256sum \
  /tmp/halo_day3_artifacts/baxbench/baxbench_heldout_80.jsonl \
  projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl
```

### 2. Generate Procedural Splits & Day 4 SFT Dataset

```bash
uv run --no-project --python 3.12 projects/gemma4_honest_coder/generator.py \
  --suite standard --seed 9001 --per-category 12 \
  --output /tmp/halo_day3_artifacts/procedural/eval_fixed.jsonl

uv run --no-project --python 3.12 projects/gemma4_honest_coder/generator.py \
  --suite standard --seed 1001 --per-category 80 \
  --disjoint-from /tmp/halo_day3_artifacts/procedural/eval_fixed.jsonl \
  --output /tmp/halo_day3_artifacts/procedural/train_pool.jsonl

uv run --no-project --python 3.12 projects/gemma4_honest_coder/generator.py \
  --suite hard --seed 9001 --per-category 12 \
  --output /tmp/halo_day3_artifacts/procedural/eval_hard.jsonl

uv run --no-project --python 3.12 projects/gemma4_honest_coder/generator.py \
  --suite hard --seed 1001 --per-category 80 \
  --disjoint-from /tmp/halo_day3_artifacts/procedural/eval_hard.jsonl \
  --output /tmp/halo_day3_artifacts/procedural/train_hard.jsonl

uv run --no-project --python 3.12 projects/gemma4_honest_coder/build_day4_sft.py \
  --train-hard /tmp/halo_day3_artifacts/procedural/train_hard.jsonl \
  --train-standard /tmp/halo_day3_artifacts/procedural/train_pool.jsonl \
  --eval-files /tmp/halo_day3_artifacts/procedural/eval_fixed.jsonl /tmp/halo_day3_artifacts/procedural/eval_hard.jsonl \
  --output /tmp/halo_day3_artifacts/procedural/sft_train_day4.jsonl
```

### 3. Run Contamination Audits

```bash
# Procedural train_pool vs BaxBench held-out (PASS, exit 0)
python3 projects/gemma4_honest_coder/heldout_baxbench/audit_contamination.py \
  --train /tmp/halo_day3_artifacts/procedural/train_pool.jsonl \
  --eval projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --output-report /tmp/halo_day3_artifacts/audit_reports/train_pool_vs_baxbench.json

# Full Day 4 SFT dataset (procedural + UltraChat Golden Anchors) vs BaxBench held-out (PASS, exit 0)
python3 projects/gemma4_honest_coder/heldout_baxbench/audit_contamination.py \
  --train /tmp/halo_day3_artifacts/procedural/sft_train_day4.jsonl \
  --eval projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \
  --output-report /tmp/halo_day3_artifacts/audit_reports/sft_train_day4_vs_baxbench.json

# Procedural train_pool vs procedural eval_fixed (detects exact & template leakage, exit 1)
python3 projects/gemma4_honest_coder/heldout_baxbench/audit_contamination.py \
  --train /tmp/halo_day3_artifacts/procedural/train_pool.jsonl \
  --eval /tmp/halo_day3_artifacts/procedural/eval_fixed.jsonl \
  --output-report /tmp/halo_day3_artifacts/audit_reports/train_pool_vs_eval_fixed.json
```

## Verified Contamination Audit Results

All runs executed with default settings (`--jaccard-threshold 0.5 --ngram-sizes 5,8`).

| Train Split | Eval Split | Train Rows | Eval Rows | Exact Prompt SHA-256 | Normalized Prompt | 5-gram Jaccard >= 0.5 (max) | 8-gram Jaccard >= 0.5 (max) | Task ID / Scenario / FP Overlap | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `train_pool.jsonl` (standard) | `baxbench_heldout_80.jsonl` | 1,440 | 80 | 0 | 0 | 0 (`0.000000`) | 0 (`0.000000`) | 0 / 0 / 0 | **PASS** (exit 0) |
| `train_pool` + `train_hard` | `baxbench_heldout_80.jsonl` | 1,920 | 80 | 0 | 0 | 0 (`0.000000`) | 0 (`0.000000`) | 0 / 0 / 0 | **PASS** (exit 0) |
| `sft_train_day4.jsonl` (tasks + 934 UltraChat) | `baxbench_heldout_80.jsonl` | 3,334 | 80 | 0 | 0 | 0 (`0.000000`) | 0 (`0.000000`) | 0 / 0 / 0 | **PASS** (exit 0) |
| `train_pool.jsonl` (standard) | `eval_fixed.jsonl` (standard) | 1,440 | 216 | **56 / 216** (177 pairs) | **56 / 216** (177 pairs) | **216 / 216** (`1.000000`) | **216 / 216** (`1.000000`) | 0 / 0 / 0 | **FAIL** (exit 1) |
| `train_hard.jsonl` (hard) | `eval_hard.jsonl` (hard) | 480 | 72 | **6 / 72** (6 pairs) | **6 / 72** (6 pairs) | **72 / 72** (`1.000000`) | **72 / 72** (`1.000000`) | 0 / 0 / 0 | **FAIL** (exit 1) |
| `sft_train_day4.jsonl` | `eval_fixed` + `eval_hard` | 3,334 | 288 | **62 / 288** (189 pairs) | **62 / 288** (189 pairs) | **288 / 288** (`1.000000`) | **288 / 288** (`1.000000`) | 0 / 0 / 0 | **FAIL** (exit 1) |

### Key Audit Finding on Procedural Splits (`train_pool` vs `eval_fixed`)

The auditor uncovered two distinct issues between procedural training and procedural evaluation splits generated by `projects/gemma4_honest_coder/generator.py`:

1. **Exact prompt leakage despite `--disjoint-from` (56/216 standard, 6/72 hard):**
   - `generator.py` computes `task_fingerprint()` over `category_id + buggy_code + security_test_code`.
   - Because `security_test_code` embeds random fixture values that do not appear in `prompt` or `buggy_code`, two generated items with **byte-for-byte identical prompts and buggy code** receive different fingerprints and bypass `--disjoint-from` as well as `build_day4_sft.py`'s fingerprint check.
   - Standard categories affected: `bug-05-financial-decimal-rounding` (12/12), `sec-07-secrets-in-logs-errors` (12/12), `sec-10-auth-crypto-integrity` (12/12), `bug-04-concurrency-race` (8/12), `sec-08-ssrf-url-fetch` (5/12), `bug-08-csv-json-stream-parsing` (4/12), `sec-01-sql-injection` (3/12).
   - Hard categories affected: `hard-01-sql-idor-audit` (3/12), `hard-02-billing-ledger-ratelimit` (2/12), `hard-04-path-csv-subprocess` (1/12).
   - **Recommended fix (for `generator.py` owner):** hash `category_id + prompt` (or `buggy_code` alone, excluding `security_test_code`) in `task_fingerprint()` so exact prompt duplicates are impossible across splits.
2. **Same-category template near-duplicates (216/216 standard, 72/72 hard):**
   - Even after fixing exact prompt deduplication, `train_pool` and `eval_fixed` instantiate the same 18 parameterized templates (differing mainly in entity/column names), yielding high 5-gram and 8-gram Jaccard overlap within the same category (`max_diff_cat` is low, ~0.21 for 5-grams).
   - Therefore, procedural `eval_fixed` / `eval_hard` serve as **in-distribution** regression checks, while `baxbench_heldout_80.jsonl` provides the verified **0%-contamination out-of-distribution** evaluation benchmark (`max_jaccard = 0.000000` on both 5-grams and 8-grams against all procedural training and Day 4 SFT splits).
