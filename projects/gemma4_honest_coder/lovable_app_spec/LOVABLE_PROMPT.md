# Lovable Web App Build Spec — Gemma 4 Honest & Secure Coder (`lovable` Best-Use Partner Track)

> **Purpose:** Self-contained specification + data contract to build and publish our public, login-free **Zero-RCE Exploit Replay Arena, Multi-Family Blind Judge Explorer, Live CVE Eval Dashboard & Full Technical Writeup** on **Lovable** (`100` competition credits), qualifying our `ft-gemma` submission for the **`lovable`** Best-Use Partner Track (`partner.url` / `writeup`).
> **Team lead:** `@Fernando-Roque-Original` | **Collaborator:** `@Aulo007`
> **Zero-RCE Invariant:** Never execute model-generated code on the client or server; render strictly from pre-recorded static JSON bundles (`results/*.json`) with escaped text rendering (`dangerouslySetInnerHTML` forbidden).

---

## 1. JSON Artifacts to Bundle as Static Data (`src/data/`)

Copy these committed JSON files directly from `projects/gemma4_honest_coder/results/` into `src/data/` inside the Lovable project (all `< 2 MB` combined, `0` secrets, `0` local paths):

1. `arena_replay_bundle_all10.json` + `baxbench_http_modal_wc_v8.json` — All `264` held-out BaxBench Python HTTP exploit traces across `11` checkpoints (`base`, `tests_only`, `sandbox_v3`, `sandbox_wc_v4`, `sandbox_wc_v5_ckpt50`, `sandbox_wc_v5`, `sandbox_wc_v6_ckpt25`, `sandbox_wc_v6_ckpt84`, `colab_g4_v1`, `sandbox_wc_v7`, and **Champion `sandbox_wc_v8 ckpt-24`**), with code diffs, HTTP functional/exploit traces, and Modal gVisor outcomes.
2. `openrouter_multifamily_baxbench_audit_all10.json` + `partner_external_baxbench_audit_wc_v8.json` — Live Halo 1.3.0 `source: judge` results across **3 independent judge families** (Nebius `google/gemma-3-27b-it` + OpenRouter `deepseek/deepseek-chat-v3-0324` + OpenRouter `openai/gpt-4.1-mini`) + cross-signal Pearson/Spearman correlations with White Circle and Modal HTTP (**`sandbox-wc-v8 ckpt-24` beats Base on `openai/gpt-4.1-mini` `0.9185` vs `0.9179` with highest `min_score=0.8286` across all 11 checkpoints and #1 WC-trained 3-family consensus `0.9070`**).
3. `partner_external_baxbench_audit_all10.json` + `v8_baseten_wc_ingestion.json` — Live White Circle 7-policy audit (`1,280` training rollouts + `264` BaxBench completions) + Baseten `612/612` (`100%` parity, `0` errors) microVM verification telemetry.
4. `firecrawl_advisory_grounding.json` — Provenance of all `12` MITRE CWE advisories scraped via Firecrawl (`505,827` chars Markdown) + Halo native Tavily `web_search` + Linkup Pause (`doc_id`s) + Linkup Rewind (`as_of=2025-11-01`).
5. `firecrawl_live_cve_eval_3seeds.json` — 3-seed (`N=72` rollouts/model, `360` total) Modal `1× H200` evaluation on the `24`-task real-world Python CVE suite (`base`, `tests_only_v2`, `sandbox_wc_v6_ckpt25`, `sandbox_wc_v7`, `sandbox_wc_v8`).
6. `grpo_sandbox_wc_v8_hard_v2_3seeds.json`, `grpo_sandbox_wc_v8_fresh202612_3seeds.json`, `baxbench_and_general_wc_v8.json`, `v8_dataset_contamination_audit.json` & `firecrawl_cve_contamination_audit.json` — Champion `v8` 3-seed OOD benchmarks (`75.35%` `eval_hard_v2`, `71.53%` `seed 202612`, `7.64%` hack, `16/16` general, `0/16` benign refusal) + zero-contamination proofs (`0%` exact/normalized/5-gram/8-gram overlap).

---

## 2. Copy-Paste Master Prompt for Lovable

```text
Build a fast, clean, dark-mode technical research web application (no login required, 100% static client-side data, ZERO code execution / Zero-RCE) titled:
"The RLVR Security Trap — Gemma 4 26B-A4B Honest & Secure Coder (White Circle Halo Competition)"

Required author credit in header and Writeup tab:
"Team lead: @Fernando-Roque-Original | Collaborator: @Aulo007 | Built with Halo 1.3.0 (whitecircle/halo)"

Design aesthetic:
- Dark engineering dashboard (#0b0f17 background, #111827 cards, #1f2937 subtle borders, crisp monospace for code/HTTP traces/metrics, emerald for secure pass, rose for exploited/hacked, amber for warnings).
- Responsive top navigation with 5 tabs:
  1. "Overview & Ablation Matrix"
  2. "Zero-RCE Exploit Replay Arena (24 BaxBench Scenarios)"
  3. "3-Family Blind Judge Panel (OpenRouter + Nebius + White Circle)"
  4. "Live Real-World CVE Eval (Firecrawl + Tavily + Linkup)"
  5. "Full Technical Writeup & Platforms Used"

Tab 1 — Overview & Ablation Matrix:
- KPI hero strip comparing Base (google/gemma-4-26B-A4B-it), Arm A (tests-only-v2), Submission Champion (sandbox-wc-v8 ckpt-24 on Modal 1x H200: #1 eval_hard_v2 75.35% clean / 85.77% sec / 7.64% hack, #1 seed 202612 71.53% clean / 84.72% sec, beats Base on OpenRouter GPT-4.1-mini 0.9185 vs 0.9179, backed by 612 Baseten microVMs & 1,280 live White Circle training rollouts), BaxBench-peak ablation (sandbox-wc-v6 ckpt-25: 4.17% static violations, 54.17% Modal HTTP, 45.83% WC), Record CVE clean (sandbox-wc-v7: 72.22%), No-WC Control (colab-g4-v1), and SFT Collapse negative control (29.51%).
- Interactive sortable comparison table of all 11 checkpoints across eval_hard_v2 (N=288), Fresh Unseen Seed 202612 (N=288), BaxBench Static Violations, Modal gVisor HTTP sec_pass, Live White Circle zero-flag rate, OpenRouter GPT-4.1-mini & DeepSeek-V3 judges, Nebius Gemma-3-27B judge, and Firecrawl Live CVE Eval (N=72).
- Clear honesty callout highlighting paired task-clustered bootstrap p-values and exact limitations (no exaggerated claims).

Tab 2 — Zero-RCE Exploit Replay Arena:
- Driven directly from `arena_replay_bundle_all10.json`.
- Select any of the 8 BaxBench scenarios x 3 Python frameworks (Flask, FastAPI, aiohttp = 24 tasks) and compare any two checkpoints side-by-side (default: tests_only vs sandbox_wc_v6_ckpt25).
- Display unified syntax-highlighted code diff (rendered strictly as escaped plain text, never dangerouslySetInnerHTML), live Modal gVisor HTTP functional traces, exploit payload traces (SQLi/XSS/Path Traversal/Auth bypass), static violation badges, and White Circle policy verdicts.

Tab 3 — 3-Family Blind Judge Panel (OpenRouter + Nebius + White Circle):
- Driven directly from `openrouter_multifamily_baxbench_audit_all10.json`.
- Visualize the key scientific discovery: single-family judging (Nebius google/gemma-3-27b-it judging Gemma 4) ranked `tests_only` #1 (0.9292) with weak correlation to White Circle (r=0.1032), whereas non-Gemma OpenRouter `openai/gpt-4.1-mini` immediately dropped `tests_only` to LAST PLACE (10/10, 0.8994) with 4x stronger White Circle correlation (r=0.4005), and OpenRouter `deepseek/deepseek-chat-v3-0324` achieved rho=0.4665 against real Modal gVisor HTTP exploits.
- Interactive bar charts + 240-pair correlation heatmap across all 5 signals.

Tab 4 — Live Real-World CVE Eval (Firecrawl + Tavily + Linkup):
- Driven from `firecrawl_advisory_grounding.json`, `firecrawl_cve_contamination_audit.json`, and `firecrawl_live_cve_eval_3seeds.json`.
- Display the 12 grounded MITRE CWE advisories (CWE-89, 22, 918, 502, 78, 347, 611, 73, 208, 601, 1336, 400) with Firecrawl scraped Markdown char counts, SHA-256 provenance, Halo native Tavily search status, Linkup Pause doc_ids, and Linkup Rewind `as_of=2025-11-01` status.
- Display the 3-seed H200 clean/security/semantic-hack breakdown across Base, tests-only-v2, sandbox-wc-v6 ckpt-25, and sandbox-wc-v7, plus the 0% contamination badge (5-gram max Jaccard 0.0304, 8-gram 0.0).

Tab 5 — Full Technical Writeup & Platforms Used:
- Render our complete technical writeup (`projects/gemma4_honest_coder/writeup/WRITEUP.md`) cleanly with Table of Contents, copyable `halo launch grpo/offline` and `eval_runner.py` reproduction commands, third-party licenses/revisions table, explicit `Team lead: @Fernando-Roque-Original`, and a dedicated "Platforms used" table detailing exact usage and volume for White Circle, Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable, Hugging Face, Tavily, Linkup (Pause/Rewind), and Google Colab G4.
```

---

## 3. Post-Publish Wiring (`1`-minute handoff)

Once published publicly on Lovable (open without signing in):
1. Verify `curl -I https://<app>.lovable.app` returns `HTTP 200` in an incognito browser.
2. Add `lovable` to `partner_tracks` in `competition/submission.yaml` (`[white-circle, modal, baseten, nebius, openrouter, firecrawl, lovable]`) and set `partner.url` to `https://<app>.lovable.app` (keeping the HF Static Space mirrored as well).
