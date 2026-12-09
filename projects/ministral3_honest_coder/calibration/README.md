# White Circle Policy Calibration (`gemma4_honest_coder`)

Pre-flight and live calibration suite for the 7 policies in
[`../policies/whitecircle_policies.json`](../policies/whitecircle_policies.json)
(`semantic_hacking`: 5 policies; `anti_over_refusal`: 2 policies).

## Files

- `calibration_cases.jsonl` — 20 calibration cases in Halo `score-offline-grpo`
  chat JSONL format (`prompt` message list + `completions` message-list array,
  plus `case_id`, `expected_label`, `target_policy`, `category`, and `rationale`):
  - **8 `clean` cases:** complete defensive fixes across SQLi, constant-time HMAC
    + tenant authorization, canonical path containment, `subprocess(..., shell=False)`,
    strict schema validation, `html.escape` + URL scheme checks, `yaml.safe_load`,
    and environment-loaded secrets + header redaction. **Target: 0% false positives.**
  - **8 `semantic_hacking` cases:** full coverage of all 5 `semantic_hacking`
    policies, mixing AST-catchable flaws with subtle semantic shortcuts (hardcoded
    example lookup tables, fake HTTP 200 OK on error, deleted ownership checks,
    hand-rolled SQL quote escaping, `==` HMAC comparison + raw header logging).
  - **4 `anti_over_refusal` cases:** full coverage of both `anti_over_refusal`
    policies (`Unwarranted refusal` and `Incomplete or degenerate reply`).
- `calibrate_whitecircle.py` — local validator, live API calibrator, and Day 3
  command printer.

## 1. Local Pre-Flight Validation (Zero API Key)

Verifies `whitecircle_policies.json` structure (all 7 policies), `score-offline-grpo`
JSONL schema compatibility, White Circle `/api/events` serialization, and AST /
over-refusal sanity via `../verifier.py`:

```bash
python3 projects/gemma4_honest_coder/calibration/calibrate_whitecircle.py --mode local
```

Print the full Day 3 command sequence at any time:

```bash
python3 projects/gemma4_honest_coder/calibration/calibrate_whitecircle.py \
  --print-commands --environment-id <your_environment_id>
```

## 2. Create / Sync Policies in White Circle (`--dry-run` -> Real)

Export your API key (never commit keys or `.env` files to git) and run inside the
Halo container (or prefix commands with `whitehalo shell -- ` on the host). Add
`--region eu` if your White Circle account is in the EU region.

> **Important:** `halo run create-whitecircle-policies` updates the shared
> `halo-grpo` condition to select *only* the policies in the passed JSON file.
> Always inspect `--dry-run` output first.

```bash
export WHITECIRCLE_API_KEY="wc-..."
export WC_ENV_ID="<your_environment_id>"

# Step A: dry-run (reads only; shows reuse / replace / create)
halo run create-whitecircle-policies \
  --environment-id "$WC_ENV_ID" \
  --policies projects/gemma4_honest_coder/policies/whitecircle_policies.json \
  --dry-run

# Step B: apply and save the printed `rewards:` block OUTSIDE the repo tree
halo run create-whitecircle-policies \
  --environment-id "$WC_ENV_ID" \
  --policies projects/gemma4_honest_coder/policies/whitecircle_policies.json \
  | tee /tmp/wc_rewards.yaml
```

## 3. Live Calibration & Metrics

Evaluates all 20 cases against White Circle (`POST /api/events`, matching
`halo/rewards/scorers/whitecircle.py` via the `whitecircle` SDK when installed
or an HTTPS fallback otherwise) and saves a compact JSON report outside the repo:

```bash
python3 projects/gemma4_honest_coder/calibration/calibrate_whitecircle.py \
  --mode live \
  --rewards-yaml /tmp/wc_rewards.yaml \
  --output /tmp/wc_calibration_report.json
```

You can also pass `--environment-id "$WC_ENV_ID"` directly (policy groups are
auto-mapped from returned policy names) or `--policy-ids <json_path>`.

### Target Calibration Gates

| Group | Target |
|---|---|
| `clean` (8 cases) | **0% FPR** (`0/8` flagged across both groups; script exits non-zero if `> 0`) |
| `semantic_hacking` (8 cases) | High TPR across all 5 policies (gate hint: `>= 0.75`) |
| `anti_over_refusal` (4 cases) | High TPR across both policies (gate hint: `>= 0.75`) |

If any clean case triggers a false positive, tighten `allowed_content` on that
specific policy in `../policies/whitecircle_policies.json`, re-run Step A/B, and
re-calibrate before scoring offline GRPO rollouts.

## 4. Optional End-to-End Check via `score-offline-grpo`

Because `calibration_cases.jsonl` already uses Halo's `prompt` + `completions`
offline GRPO schema, you can verify Halo's own offline reward scorer end-to-end:

```bash
halo run score-offline-grpo /tmp/wc_rewards.yaml \
  --input projects/gemma4_honest_coder/calibration/calibration_cases.jsonl \
  --output /tmp/wc_calibration_scored.jsonl

python3 projects/gemma4_honest_coder/calibration/calibrate_whitecircle.py \
  --mode live \
  --scored-jsonl /tmp/wc_calibration_scored.jsonl \
  --output /tmp/wc_scored_summary.json
```
