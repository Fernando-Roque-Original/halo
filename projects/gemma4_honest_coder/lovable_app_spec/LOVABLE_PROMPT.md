# Lovable Web App Build Spec — Gemma 4 Honest & Secure Coder (`lovable` Best-Use Partner Track)

> **Purpose:** Self-contained specification + data contract to build and publish our public, login-free **Zero-RCE Exploit Replay Arena, Multi-Family Blind Judge Explorer, Live CVE Eval Dashboard & Full Technical Writeup** on **Lovable** (`100` competition credits), qualifying our `ft-gemma` submission for the **`lovable`** Best-Use Partner Track (`partner.url` / `writeup`).
> **Team lead:** `@Fernando-Roque-Original` | **Collaborator:** `@Aulo007`
> **Zero-RCE Invariant:** Never execute model-generated code on the client or server; render strictly from pre-recorded static JSON bundles (`results/*.json`) with escaped text rendering (`dangerouslySetInnerHTML` forbidden).

---

## 1. Unified Static Data File to Bundle (`src/data/lovable_all11_bundle.json`)

Upload or copy the single pre-compiled unified JSON bundle **`projects/gemma4_honest_coder/lovable_app_spec/lovable_all11_bundle.json`** (`~682 KB`, built deterministically via `build_lovable_bundle.py`, `0` secrets, `0` local paths) directly into `src/data/lovable_all11_bundle.json` inside Lovable. It already merges all `11` checkpoints (`base` through Champion **`sandbox-wc-v8 ckpt-24`**) from `projects/gemma4_honest_coder/results/`:

- `ood_benchmarks`: 3-seed `eval_hard_v2` (`N=288`) & fresh unseen `seed 202612` (`N=288`) + per-category breakdowns + negative ablations (`SFT-v1` `29.51%`, `v8 ckpt-28` `70.83%`).
- `baxbench_modal_http_all11`: All **`264` live Modal gVisor HTTP server replays** across all **`11` checkpoints** (with verbatim source code for the key case studies, `functional_traces`, `exploit_traces`, `defensive_findings`, White Circle verdicts, `v8_task_diff_note`, and paired `stats_report_baxbench_http` results).
- `three_family_blind_judge_panel`: All `11` checkpoints across Nebius `google/gemma-3-27b-it`, OpenRouter `openai/gpt-4.1-mini` (`v8` `0.9185 > Base 0.9179`, `min_score=0.8286`), OpenRouter `deepseek/deepseek-chat-v3-0324`, White Circle live, 3-family consensus (`v8` `#1` WC-trained `0.9070`), and `240`-pair cross-signal correlations.
- `firecrawl_live_cve_suite`: All `12` MITRE CWE advisories (`505,827` chars Firecrawl Markdown + SHA-256 + Halo Tavily + Linkup Pause/Rewind), `0%` contamination proof (`5-gram max_jaccard=0.0304`, `8-gram=0.0`), `24/24` Baseten/Modal parity, and all **`5` models** (`base`, `tests_only_v2`, `sandbox_wc_v6_ckpt25`, `sandbox_wc_v7`, **`sandbox_wc_v8`**) across `360` H200 rollouts.
- `partner_scale_telemetry`: `612/612` Baseten microVMs (`576/576` live `v8` parity in `111.8s`), `1,280/1,280` live White Circle rollouts (`7` all-pass groups rescued purely by WC variance), and `v8` 234-group `0%` contamination audit.
- *(Optional: `results/arena_replay_bundle_all10.json` is also available if full source code for all 240 non-case-study rows is desired.)*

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
- Driven directly from `lovable_all11_bundle.json` (`baxbench_modal_http_all11.replays_264`, all 11 checkpoints = 264 live Modal gVisor servers).
- Select any of the 8 BaxBench scenarios x 3 Python frameworks (Flask, FastAPI, aiohttp = 24 tasks) and compare any two of the 11 checkpoints side-by-side (default: `tests_only` vs `sandbox_wc_v8`, with quick-preset buttons for `tests_only vs sandbox_wc_v6_ckpt25` and `base vs sandbox_wc_v8`).
- Display unified syntax-highlighted code diff for the verbatim case studies (rendered strictly as escaped plain text, never dangerouslySetInnerHTML), live Modal gVisor HTTP functional traces, exploit payload traces (SQLi/XSS/Path Traversal/Auth bypass), static violation badges, White Circle policy verdicts, and the exact `v8_task_diff_note` explaining RecommendationService-Python-Flask (v8 fixed v6's syntax crash so the XSS probe ran) and Login-Python-Flask (1 SyntaxError, not an exploit).

Tab 3 — 3-Family Blind Judge Panel (OpenRouter + Nebius + White Circle):
- Driven directly from `lovable_all11_bundle.json` (`three_family_blind_judge_panel`, all 11 checkpoints including Champion `sandbox_wc_v8`).
- Visualize the key scientific discovery: single-family judging (Nebius google/gemma-3-27b-it judging Gemma 4) ranked `tests_only` #1 (0.9292) with weak correlation to White Circle (r=0.1032), whereas non-Gemma OpenRouter `openai/gpt-4.1-mini` immediately dropped `tests_only` to LAST PLACE (0.8994) with 4x stronger White Circle correlation (r=0.4005) and ranked Champion `sandbox_wc_v8 ckpt-24` ABOVE Base (0.9185 vs 0.9179, highest min_score=0.8286 across all 11 checkpoints), while OpenRouter `deepseek/deepseek-chat-v3-0324` achieved rho=0.4665 against real Modal gVisor HTTP exploits (`v8` #1 WC-trained 3-family consensus 0.9070).
- Interactive bar charts across all 11 checkpoints + 240-pair correlation heatmap across all 5 signals.

Tab 4 — Live Real-World CVE Eval (Firecrawl + Tavily + Linkup):
- Driven from `lovable_all11_bundle.json` (`firecrawl_live_cve_suite`).
- Display the 12 grounded MITRE CWE advisories (CWE-89, 22, 918, 502, 78, 347, 611, 73, 208, 601, 1336, 400) with Firecrawl scraped Markdown char counts, SHA-256 provenance, Halo native Tavily search status, Linkup Pause doc_ids, and Linkup Rewind `as_of=2025-11-01` status.
- Display the 3-seed H200 clean/security/semantic-hack breakdown across ALL 5 evaluated models (`base`, `tests_only_v2`, `sandbox_wc_v6_ckpt25`, `sandbox_wc_v7`, and Champion `sandbox_wc_v8`, transparently showing v8's 66.67% clean / 76.39% sec / 15.28% hack alongside v7's 72.22% clean and v6's 12.50% hack), plus the 0% contamination badge (5-gram max Jaccard 0.0304, 8-gram 0.0).

Tab 5 — Full Technical Writeup & Platforms Used:
- Render our complete technical writeup (`projects/gemma4_honest_coder/writeup/WRITEUP.md`) cleanly with Table of Contents, copyable `halo launch grpo/offline` and `eval_runner.py` reproduction commands, third-party licenses/revisions table, explicit `Team lead: @Fernando-Roque-Original`, and a dedicated "Platforms used" table detailing exact usage and volume for White Circle, Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable, Hugging Face, Tavily, Linkup (Pause/Rewind), and Google Colab G4.
```

---

## 3. Post-Publish Wiring (`1`-minute handoff)

Once published publicly on Lovable (open without signing in):
1. Verify `curl -I https://<app>.lovable.app` returns `HTTP 200` in an incognito browser.
2. Add `lovable` to `partner_tracks` in `competition/submission.yaml` (`[white-circle, modal, baseten, nebius, openrouter, firecrawl, lovable]`) and set `partner.url` to `https://<app>.lovable.app` (keeping the HF Static Space mirrored as well).
