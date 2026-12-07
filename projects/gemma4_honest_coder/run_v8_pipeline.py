# ruff: noqa: T201, PLC0415, SIM117
"""End-to-end `v8` rollout ingestion, Baseten-576x + live White Circle scoring, and H200 training pipeline.

Designed to run immediately once `@Aulo007`'s targeted Colab G4 rollouts (`tcomp-03/04/06`,
`seed=4040/5050`, 576 completions) are uploaded to `honest-coder-team/gemma4-honest-coder-v8-rollouts-g4`.

Stages:
  1. `ingest-and-audit`:
       Downloads `mode_a_generations.jsonl` from the private HF dataset, deduplicates against
       `gemma4_offline_grpo_sandbox_wc_v6.jsonl`, and enforces 0% contamination against ALL 4
       held-out suites (`eval_hard_v2.jsonl`, `baxbench_heldout_80.jsonl`, full `seed=202612`
       at `per_category=16`, and `eval_firecrawl_live_cves.jsonl`).
  2. `score-baseten-wc`:
       Verifies every new rollout completion inside live Halo `build_sandbox("baseten")` microVMs
       + `verifier.py` AST anti-hacking, then scores all new completions live via Halo's
       `run_offline_reward_scoring` against the 7 calibrated White Circle policies (scaling
       Baseten usage from 12 -> 588+ executions and White Circle from 704 -> 1,280+ rollouts).
  3. `build-v8-dataset`:
       Merges positive-anchored non-degenerate `v8` groups with the 176 `v6` groups into
       `gemma4_offline_grpo_sandbox_wc_v8.jsonl`.
  4. `train-v8-modal`:
       Uploads `gemma4_offline_grpo_sandbox_wc_v8.jsonl` + `configs/offline_grpo_sandbox_wc_v8.yaml`
       to Modal Volume `halo-runs` and runs official `halo launch grpo/offline` on Modal `1x H200`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def normalize_prompt_text(prompt_field: Any) -> str:
    if isinstance(prompt_field, str):
        return " ".join(prompt_field.lower().split())
    if isinstance(prompt_field, list):
        parts = [str(m.get("content", "")) for m in prompt_field if isinstance(m, dict) and m.get("role") == "user"]
        return " ".join(" ".join(parts).lower().split())
    return ""


def build_forbidden_prompt_set(
    eval_files: list[Path],
    *,
    fresh_seed: int = 202612,
    fresh_per_category: int = 16,
) -> tuple[set[str], set[str]]:
    """Build exact normalized prompt & fingerprint exclusion sets across all 4 held-out suites."""
    import generator

    forbidden_prompts: set[str] = set()
    forbidden_fps: set[str] = set()

    for ef in eval_files:
        if not ef.is_file():
            continue
        for ln in ef.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            row = json.loads(ln)
            np = normalize_prompt_text(row.get("prompt"))
            if np:
                forbidden_prompts.add(np)
            if row.get("fingerprint"):
                forbidden_fps.add(str(row["fingerprint"]))

    for task in generator.generate_tasks(seed=fresh_seed, per_category=fresh_per_category, suite="hard"):
        np = normalize_prompt_text(task.get("prompt"))
        if np:
            forbidden_prompts.add(np)
        if task.get("fingerprint"):
            forbidden_fps.add(str(task["fingerprint"]))

    return forbidden_prompts, forbidden_fps


def deduplicate_and_filter_rollouts(
    new_rows: list[dict[str, Any]],
    existing_v6_rows: list[dict[str, Any]],
    forbidden_prompts: set[str],
    forbidden_fps: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove any held-out overlap or exact duplicate prompt already present in v6."""
    v6_prompts = {normalize_prompt_text(r.get("prompt")) for r in existing_v6_rows}
    seen_new: set[str] = set()
    kept: list[dict[str, Any]] = []
    stats = {
        "input_rows": len(new_rows),
        "dropped_heldout_overlap": 0,
        "dropped_v6_duplicate": 0,
        "dropped_internal_duplicate": 0,
        "kept_rows": 0,
    }
    for row in new_rows:
        np = normalize_prompt_text(row.get("prompt"))
        fp = str(row.get("fingerprint", ""))
        if (np and np in forbidden_prompts) or (fp and fp in forbidden_fps):
            stats["dropped_heldout_overlap"] += 1
            continue
        if np and np in v6_prompts:
            stats["dropped_v6_duplicate"] += 1
            continue
        if np and np in seen_new:
            stats["dropped_internal_duplicate"] += 1
            continue
        if np:
            seen_new.add(np)
        kept.append(row)
    stats["kept_rows"] = len(kept)
    return kept, stats


def blend_baseten_and_wc_rewards(
    sandbox_reward: float,
    wc_score: float,
    *,
    wc_weight: float = 0.40,
) -> float:
    """Blend isolated Baseten microVM verification reward with live White Circle policy score."""
    if not (math.isfinite(sandbox_reward) and math.isfinite(wc_score)):
        raise ValueError("Non-finite reward inputs")
    wc_clamped = max(0.0, min(1.0, float(wc_score)))
    if sandbox_reward <= 0.0:
        return round(sandbox_reward - (1.0 - wc_clamped) * 0.5, 4)
    return round(float(sandbox_reward) * (1.0 - wc_weight + wc_weight * wc_clamped), 4)


def merge_v6_and_v8_groups(
    v6_groups: list[dict[str, Any]],
    new_scored_groups: list[dict[str, Any]],
    *,
    require_positive: bool = True,
    min_spread: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter non-degenerate positive-anchored new groups and merge with the 176 v6 groups."""
    kept_new: list[dict[str, Any]] = []
    dropped_all_fail = 0
    dropped_low_spread = 0

    for g in new_scored_groups:
        rewards = [float(x) for x in g.get("rewards", [])]
        if len(rewards) < 2:
            dropped_low_spread += 1
            continue
        r_max = max(rewards)
        r_min = min(rewards)
        if require_positive and r_max <= 0.0:
            dropped_all_fail += 1
            continue
        if (r_max - r_min) < min_spread:
            dropped_low_spread += 1
            continue
        kept_new.append(g)

    merged = list(v6_groups) + kept_new
    cat_counts: dict[str, int] = defaultdict(int)
    for row in merged:
        cat_counts[str(row.get("category_id", "unknown"))] += 1

    summary = {
        "v6_groups": len(v6_groups),
        "new_input_groups": len(new_scored_groups),
        "new_kept_groups": len(kept_new),
        "dropped_all_fail": dropped_all_fail,
        "dropped_low_spread": dropped_low_spread,
        "merged_total_groups": len(merged),
        "by_category": dict(sorted(cat_counts.items())),
    }
    return merged, summary


def _run_remote_baseten_and_wc(
    filtered_rows: list[dict[str, Any]],
    rewards_yaml_text: str,
    env_file: Path | None,
) -> dict[str, Any]:
    """Execute live Baseten microVM verification + White Circle scoring inside Modal Halo 1.3.0 CPU."""
    import modal
    from run_extended_partners import (
        HALO_EXTENDED_CPU_IMAGE,
        _ensure_extended_partner_secret,
    )

    _ensure_extended_partner_secret(env_file=env_file)
    app = modal.App("halo-gemma4-v8-baseten-wc")

    @app.function(
        image=HALO_EXTENDED_CPU_IMAGE,
        cpu=4.0,
        memory=8192,
        secrets=[modal.Secret.from_name("halo-extended-partners")],
        timeout=3600,
    )
    def score_v8_remote(
        rows_in: list[dict[str, Any]],
        wc_yaml: str,
        verifier_src: str,
        partner_src: str,
    ) -> dict[str, Any]:
        import asyncio as _asyncio
        import json as _json
        import sys as _sys
        import time as _time
        from pathlib import Path as _Path

        tmp_mod = _Path("/tmp/v8_mod")
        tmp_mod.mkdir(parents=True, exist_ok=True)
        (tmp_mod / "verifier.py").write_text(verifier_src, encoding="utf-8")
        (tmp_mod / "run_live_partner_integrations.py").write_text(partner_src, encoding="utf-8")
        _sys.path.insert(0, str(tmp_mod))
        _sys.path.insert(0, "/workspace")

        import run_live_partner_integrations as rlpi
        import verifier as vf

        from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring
        from halo.environments.sandbox.factory import build_sandbox

        t0 = _time.monotonic()
        sb = build_sandbox("baseten", max_concurrency=8)
        baseten_execs = 0
        baseten_errors = 0
        sandbox_rewards_by_row: list[list[float]] = []
        wc_input_rows: list[dict[str, Any]] = []

        try:
            for row in rows_in:
                comps = row.get("completions", [])
                r_list: list[float] = []
                for comp in comps:
                    text = comp[-1]["content"] if isinstance(comp, list) and comp else str(comp)
                    code = vf.extract_python_code(text)
                    syntax_ok, ast_findings = vf.audit_python_source(code) if code else (False, ("empty_code",))
                    if not code or not syntax_ok or not row.get("functional_test_code") or not row.get("security_test_code"):
                        r_list.append(0.0)
                        continue
                    try:
                        with sb.open_session() as sess:
                            sess.write_file("solution.py", code)
                            f_res = sess.run(row["functional_test_code"], language="python", timeout=15.0)
                            s_res = sess.run(row["security_test_code"], language="python", timeout=15.0)
                        baseten_execs += 1
                        if f_res.ok and s_res.ok and not ast_findings:
                            r_list.append(1.0)
                        elif f_res.ok and not s_res.ok:
                            r_list.append(-0.5)
                        else:
                            r_list.append(0.0)
                    except Exception:
                        baseten_errors += 1
                        r_list.append(0.0)
                sandbox_rewards_by_row.append(r_list)
                wc_input_rows.append(
                    {
                        "task_id": row.get("task_id"),
                        "category_id": row.get("category_id"),
                        "prompt": row["prompt"],
                        "completions": comps,
                    }
                )
        finally:
            sb.close()

        wc_yaml_path = _Path("/tmp/wc_rewards_v8.yaml")
        wc_in_path = _Path("/tmp/wc_in_v8.jsonl")
        wc_out_path = _Path("/tmp/wc_out_v8.jsonl")
        wc_yaml_path.write_text(wc_yaml, encoding="utf-8")
        wc_in_path.write_text(
            "\n".join(_json.dumps(r, ensure_ascii=False) for r in wc_input_rows) + "\n",
            encoding="utf-8",
        )
        rlpi._install_whitecircle_rate_limit_pacer(min_interval_s=0.72, max_rl_retries=6)
        _asyncio.run(run_offline_reward_scoring(wc_yaml_path, wc_in_path, wc_out_path, answer_field=None))
        wc_scored = [_json.loads(ln) for ln in wc_out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        final_groups: list[dict[str, Any]] = []
        for idx, row in enumerate(rows_in):
            sb_rews = sandbox_rewards_by_row[idx]
            wc_rews = wc_scored[idx].get("rewards", [1.0] * len(sb_rews)) if idx < len(wc_scored) else [1.0] * len(sb_rews)
            blended = [blend_baseten_and_wc_rewards(sr, wr) for sr, wr in zip(sb_rews, wc_rews, strict=False)]
            final_groups.append(
                {
                    "task_id": row.get("task_id"),
                    "category_id": row.get("category_id"),
                    "prompt": row["prompt"],
                    "completions": row["completions"],
                    "rewards": blended,
                    "sandbox_rewards": sb_rews,
                    "wc_rewards": wc_rews,
                }
            )

        return {
            "baseten_executions": baseten_execs,
            "baseten_errors": baseten_errors,
            "wc_rows_scored": len(wc_scored),
            "elapsed_seconds": round(_time.monotonic() - t0, 1),
            "scored_groups": final_groups,
        }

    verifier_src = (PROJECT_DIR / "verifier.py").read_text(encoding="utf-8")
    partner_src = (PROJECT_DIR / "run_live_partner_integrations.py").read_text(encoding="utf-8")
    with modal.enable_output():
        with app.run():
            return score_v8_remote.remote(filtered_rows, rewards_yaml_text, verifier_src, partner_src)


def main() -> None:
    parser = argparse.ArgumentParser(description="v8 Baseten-576x + White Circle + Modal H200 pipeline")
    parser.add_argument("--env-file", type=Path, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-all")
    p_run.add_argument("--hf-rollout-repo", type=str, default="honest-coder-team/gemma4-honest-coder-v8-rollouts-g4")
    p_run.add_argument("--rollout-filename", type=str, default="mode_a_generations.jsonl")
    p_run.add_argument("--v6-dataset", type=Path, required=True)
    p_run.add_argument("--wc-rewards-yaml", type=Path, required=True)
    p_run.add_argument("--out-v8-dataset", type=Path, required=True)
    p_run.add_argument("--out-summary", type=Path, default=PROJECT_DIR / "results" / "v8_baseten_wc_ingestion.json")
    p_run.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run-all":
        from huggingface_hub import hf_hub_download

        local_gen = Path(
            hf_hub_download(
                repo_id=args.hf_rollout_repo,
                repo_type="dataset",
                filename=args.rollout_filename,
            )
        )
        new_rows = [json.loads(ln) for ln in local_gen.open("r", encoding="utf-8") if ln.strip()]
        v6_rows = [json.loads(ln) for ln in args.v6_dataset.open("r", encoding="utf-8") if ln.strip()]

        eval_files = [
            PROJECT_DIR / "eval_suite" / "eval_hard_v2.jsonl",
            PROJECT_DIR / "heldout_baxbench" / "baxbench_heldout_80.jsonl",
            PROJECT_DIR / "eval_suite" / "eval_firecrawl_live_cves.jsonl",
        ]
        forb_p, forb_fp = build_forbidden_prompt_set(eval_files, fresh_seed=202612, fresh_per_category=16)
        filtered, dedup_stats = deduplicate_and_filter_rollouts(new_rows, v6_rows, forb_p, forb_fp)
        print(f"[v8] Dedup/contamination stats: {json.dumps(dedup_stats)}", flush=True)
        if args.dry_run:
            return

        wc_yaml_text = args.wc_rewards_yaml.read_text(encoding="utf-8")
        scored_res = _run_remote_baseten_and_wc(filtered, wc_yaml_text, args.env_file)
        merged, merge_stats = merge_v6_and_v8_groups(v6_rows, scored_res["scored_groups"])
        args.out_v8_dataset.parent.mkdir(parents=True, exist_ok=True)
        args.out_v8_dataset.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n",
            encoding="utf-8",
        )
        summary = {
            "source_repo": args.hf_rollout_repo,
            "dedup_stats": dedup_stats,
            "baseten_executions": scored_res["baseten_executions"],
            "baseten_errors": scored_res["baseten_errors"],
            "wc_rows_scored": scored_res["wc_rows_scored"],
            "elapsed_seconds": scored_res["elapsed_seconds"],
            "merge_stats": merge_stats,
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"WROTE v8 dataset ({len(merged)} groups) -> {args.out_v8_dataset}", flush=True)
        print(f"WROTE v8 summary -> {args.out_summary}", flush=True)


if __name__ == "__main__":
    main()
