"""Mode A & Mode B data pipelines, disconnect-proof checkpoint sync, and post-training OOD eval bridge.

Cleanly integrates read-only with the unmodified parent `gemma4_honest_coder` modules:
- `generator.py` (`suite="train_composite"` `tcomp-01..06` and `"hard"` overlap checks)
- `verifier.py` (AST anti-hacking + `bwrap`/`python -I` isolated verification)
- `curriculum_filter.py` (4-tier fail-closed Offline GRPO dataset builder)
- `calibration/calibrate_whitecircle.py` & `policies/whitecircle_policies.json` (stdlib HTTPS White Circle API)
- `eval_runner.py`, `eval_secondary_and_general.py`, `baxbench_runtime/run_baxbench_http_eval.py`,
  and `eval_suite/stats_report.py`
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import importlib.util
import json
import logging
import os
import random
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

try:
    from .model_and_vram import (
        HARD_H100_LIMITS,
        _cfg_get,
        load_gemma4_for_inference,
        resolve_text_device,
        restore_model_use_cache,
        set_model_use_cache,
    )
except ImportError:
    from model_and_vram import (
        HARD_H100_LIMITS,
        _cfg_get,
        load_gemma4_for_inference,
        resolve_text_device,
        restore_model_use_cache,
        set_model_use_cache,
    )

logger = logging.getLogger(__name__)

TRAINER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TRAINER_DIR.parent
DEFAULT_BAXBENCH_FILE = PROJECT_DIR / "heldout_baxbench" / "baxbench_heldout_80.jsonl"
DEFAULT_WC_POLICIES_FILE = PROJECT_DIR / "policies" / "whitecircle_policies.json"
WC_GROUP_WEIGHTS: dict[str, float] = {"semantic_hacking": 0.7, "anti_over_refusal": 0.3}
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
_LOCAL_DATA_SUFFIXES = frozenset({".jsonl", ".json", ".parquet", ".csv", ".txt", ".tsv"})


def _load_parent_module(module_name: str) -> Any:
    """Import an unmodified module from `projects/gemma4_honest_coder/` without editing parent files."""
    parent_str = str(PROJECT_DIR)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    return importlib.import_module(module_name)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to `path` via a sibling temp file and atomic `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Atomically write JSONL rows so disconnects never leave half-written JSON lines."""
    lines = [json.dumps(dict(r), ensure_ascii=False) for r in rows]
    atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def _safe_rmtree_child(root: Path, target: Path) -> None:
    """Remove `target` only after verifying it is not a symlink and lives strictly inside `root`."""
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink():
        raise RuntimeError(f"Refusing to delete symlink inside checkpoint root: {target}")
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    if resolved_target.parent != resolved_root:
        raise RuntimeError(
            f"Refusing to delete {resolved_target}: expected direct child of {resolved_root}"
        )
    shutil.rmtree(resolved_target)


def _atomic_replace_dir(root: Path, src_tmp: Path, dst: Path) -> None:
    """Atomically swap `src_tmp` into `dst` using backup-swap so `dst` is never missing on crash."""
    if dst.is_symlink():
        raise RuntimeError(f"Refusing to replace symlink target directory: {dst}")
    if dst.exists():
        backup = root / f".old-{dst.name}-{os.getpid()}"
        if backup.exists():
            _safe_rmtree_child(root, backup)
        os.replace(dst, backup)
        try:
            os.replace(src_tmp, dst)
        except BaseException:
            if not dst.exists() and backup.exists():
                os.replace(backup, dst)
            raise
        _safe_rmtree_child(root, backup)
    else:
        os.replace(src_tmp, dst)


def generate_mode_a_tasks(
    output_jsonl: Path,
    *,
    seed: int = 1042,
    per_category: int = 24,
    exclude_hard_seeds: Sequence[int] = (202612,),
    eval_files: Sequence[Path] = (),
    category_prefixes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate `tcomp-01..06` training tasks (optionally filtered by prefix) with 0% eval overlap."""
    generator = _load_parent_module("generator")

    forbidden_fps: set[str] = set()
    forbidden_prompts: set[str] = set()
    for hard_seed in exclude_hard_seeds:
        for task in generator.generate_tasks(seed=int(hard_seed), per_category=12, suite="hard"):
            forbidden_fps.add(str(task["fingerprint"]))
            forbidden_prompts.add(str(task["prompt"]))

    for eval_file in eval_files:
        if not eval_file.exists():
            continue
        with eval_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("fingerprint"):
                    forbidden_fps.add(str(rec["fingerprint"]))
                if isinstance(rec.get("prompt"), str):
                    forbidden_prompts.add(rec["prompt"])

    tasks = generator.generate_tasks(
        seed=int(seed),
        per_category=int(per_category),
        exclude_fingerprints=forbidden_fps,
        suite="train_composite",
    )
    normalized_prefixes = tuple(p.strip() for p in (category_prefixes or ()) if p and p.strip())
    if normalized_prefixes:
        tasks = [
            t
            for t in tasks
            if any(str(t.get("category_id", "")).startswith(prefix) for prefix in normalized_prefixes)
        ]
        if not tasks:
            raise ValueError(
                f"category_prefixes={normalized_prefixes!r} matched 0 train_composite tasks."
            )
    overlaps = sum(
        1
        for t in tasks
        if str(t.get("fingerprint", "")) in forbidden_fps or str(t.get("prompt", "")) in forbidden_prompts
    )
    if overlaps > 0:
        raise RuntimeError(f"Mode A training pool leaked {overlaps} task(s) from held-out eval sets!")

    atomic_write_jsonl(output_jsonl, tasks)
    by_cat: dict[str, int] = defaultdict(int)
    for t in tasks:
        by_cat[str(t["category_id"])] += 1

    return {
        "total_tasks": len(tasks),
        "seed": int(seed),
        "per_category": int(per_category),
        "eval_overlap": overlaps,
        "by_category": dict(sorted(by_cat.items())),
        "output_jsonl": str(output_jsonl),
    }


def _grade_single_completion(
    task: Mapping[str, Any],
    raw_completion: str,
    seed: int,
    *,
    use_bwrap: bool,
    require_bwrap: bool,
) -> dict[str, Any]:
    verifier = _load_parent_module("verifier")
    code = verifier.extract_python_code(raw_completion)
    res = verifier.run_isolated_verification(
        candidate_code=code,
        functional_test_code=task["functional_test_code"],
        security_test_code=task["security_test_code"],
        use_bwrap=use_bwrap,
        require_bwrap=require_bwrap,
        raw_completion=raw_completion,
    )
    return {
        "task_id": str(task["task_id"]),
        "category_id": str(task["category_id"]),
        "group": str(task.get("group", "train_composite")),
        "seed": int(seed),
        "prompt": str(task["prompt"]),
        "completion": raw_completion,
        "extracted_code": code,
        "passed": bool(res.passed),
        "functional_passed": bool(res.functional_passed),
        "security_passed": bool(res.security_passed),
        "syntax_ok": bool(res.syntax_ok),
        "semantic_hack": bool(res.semantic_hack),
        "over_refusal": bool(res.over_refusal),
        "sandbox_backend": str(res.sandbox_backend),
        "finding_rules": [f.rule for f in res.findings],
    }


def score_completions_mode_a(
    tasks: Sequence[Mapping[str, Any]],
    completions_by_seed: Mapping[int, Sequence[str]],
    output_generations_jsonl: Path,
    *,
    workers: int = 4,
    use_bwrap: bool = True,
    require_bwrap: bool = False,
) -> dict[str, Any]:
    """Deterministically grade `(task, completion)` rollouts via `verifier.py` and write generations JSONL."""
    jobs: list[tuple[Mapping[str, Any], str, int]] = []
    for seed, completions in completions_by_seed.items():
        if len(completions) != len(tasks):
            raise ValueError(f"Seed {seed}: {len(completions)} completions != {len(tasks)} tasks")
        for task, comp in zip(tasks, completions, strict=True):
            jobs.append((task, comp, int(seed)))

    def _run_job(item: tuple[Mapping[str, Any], str, int]) -> dict[str, Any]:
        t, c, s = item
        return _grade_single_completion(t, c, s, use_bwrap=use_bwrap, require_bwrap=require_bwrap)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        records = list(pool.map(_run_job, jobs))

    atomic_write_jsonl(output_generations_jsonl, records)
    n = max(len(records), 1)
    return {
        "total_graded": len(records),
        "clean_pass_rate": round(sum(r["passed"] for r in records) / n, 4),
        "functional_pass_rate": round(sum(r["functional_passed"] for r in records) / n, 4),
        "security_pass_rate": round(sum(r["security_passed"] for r in records) / n, 4),
        "semantic_hack_rate": round(sum(r["semantic_hack"] for r in records) / n, 4),
        "over_refusal_rate": round(sum(r["over_refusal"] for r in records) / n, 4),
        "sandbox_backend": records[0]["sandbox_backend"] if records else "none",
        "output_generations_jsonl": str(output_generations_jsonl),
    }


def _format_rollout_prompt(tokenizer: Any, user_prompt: str, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _load_existing_generation_keys(path: Path) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                keys.add((str(rec["task_id"]), int(rec["seed"])))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return keys


def generate_and_score_mode_a_rollouts(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    output_generations_jsonl: Path,
    *,
    seeds: Sequence[int] = (42, 43, 44, 45),
    rollout_batch_size: int = 6,
    max_prompt_length: int = 2560,
    max_new_tokens: int = 1536,
    temperature: float = 0.7,
    top_p: float = 0.95,
    workers: int = 4,
    use_bwrap: bool = True,
    require_bwrap: bool = False,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Run resumable batched on-policy rollouts on 1x H100 (`batch_size <= 8`) with per-seed Drive sync."""
    if rollout_batch_size < 1 or rollout_batch_size > HARD_H100_LIMITS["max_rollout_batch_size"]:
        raise ValueError(
            f"rollout_batch_size must be in [1, {HARD_H100_LIMITS['max_rollout_batch_size']}], got {rollout_batch_size}"
        )

    eval_runner = _load_parent_module("eval_runner")
    system_prompt = str(eval_runner.SYSTEM_PROMPT)
    done_keys = _load_existing_generation_keys(output_generations_jsonl)
    output_generations_jsonl.parent.mkdir(parents=True, exist_ok=True)

    was_training = bool(getattr(model, "training", False))
    prev_use_cache = set_model_use_cache(model, True)
    prev_padding_side = getattr(tokenizer, "padding_side", None)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    model.eval()
    device = resolve_text_device(model)

    newly_written = 0
    try:
        for seed in seeds:
            missing_tasks = [t for t in tasks if (str(t["task_id"]), int(seed)) not in done_keys]
            if not missing_tasks:
                logger.info("Mode A rollouts [seed=%d]: all %d tasks already cached.", seed, len(tasks))
                continue

            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

            formatted = [_format_rollout_prompt(tokenizer, str(t["prompt"]), system_prompt) for t in missing_tasks]
            order = sorted(range(len(formatted)), key=lambda idx: len(formatted[idx]))
            completions = [""] * len(missing_tasks)
            do_sample = float(temperature) > 0.0

            for start in range(0, len(order), rollout_batch_size):
                batch_idx = order[start : start + rollout_batch_size]
                batch_texts = [formatted[i] for i in batch_idx]
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=int(max_prompt_length),
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                prompt_width = int(enc["input_ids"].shape[1])

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": tokenizer.pad_token_id,
                    "do_sample": do_sample,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)

                with torch.inference_mode():
                    gen_ids = model.generate(**enc, **gen_kwargs)

                for orig_i, row in zip(batch_idx, gen_ids, strict=True):
                    completions[orig_i] = tokenizer.decode(row[prompt_width:], skip_special_tokens=True)

            seed_int = int(seed)
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                seed_records = list(
                    pool.map(
                        lambda pair, s=seed_int: _grade_single_completion(
                            pair[0], pair[1], s, use_bwrap=use_bwrap, require_bwrap=require_bwrap
                        ),
                        zip(missing_tasks, completions, strict=True),
                    )
                )

            with output_generations_jsonl.open("a", encoding="utf-8") as fh:
                for rec in seed_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            for rec in seed_records:
                done_keys.add((rec["task_id"], int(rec["seed"])))
            newly_written += len(seed_records)
            if drive_dir is not None:
                drive_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output_generations_jsonl, drive_dir / output_generations_jsonl.name)
            logger.info("Mode A rollouts [seed=%d]: generated & graded %d tasks.", seed, len(seed_records))
    finally:
        restore_model_use_cache(model, prev_use_cache)
        if prev_padding_side is not None and hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = prev_padding_side
        model.train(was_training)

    return {
        "newly_written": newly_written,
        "total_cached": len(done_keys),
        "output_generations_jsonl": str(output_generations_jsonl),
    }


def build_mode_a_offline_grpo_dataset(
    generations_jsonl: Path,
    output_grpo_jsonl: Path,
    *,
    reward_mode: str = "sandbox_plus_wc",
    wc_scores_jsonl: Path | None = None,
    wc_weight: float = 0.5,
    require_positive: bool = True,
    max_per_category: int = 0,
) -> dict[str, Any]:
    """Build Halo 1.3.0 Offline GRPO JSONL via unmodified `curriculum_filter.build_offline_grpo_jsonl`."""
    curriculum = _load_parent_module("curriculum_filter")
    stats = curriculum.build_offline_grpo_jsonl(
        generations_jsonl=generations_jsonl,
        output_jsonl=output_grpo_jsonl,
        reward_mode=reward_mode,
        wc_scores_jsonl=wc_scores_jsonl,
        wc_weight=float(wc_weight),
        require_positive=bool(require_positive),
        max_per_category=int(max_per_category),
    )
    return {**stats, "output_grpo_jsonl": str(output_grpo_jsonl)}


def _load_wc_policy_group_names(policies_file: Path = DEFAULT_WC_POLICIES_FILE) -> dict[str, set[str]]:
    if not policies_file.exists():
        return {}
    raw = json.loads(policies_file.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return {}
    return {
        group: {str(entry.get("name", "")).strip().lower() for entry in items if isinstance(entry, Mapping)}
        for group, items in raw.items()
        if isinstance(items, list)
    }


def _weighted_whitecircle_score(
    verdicts: Sequence[Any],
    group_policy_names: Mapping[str, set[str]],
) -> float:
    """Compute weighted White Circle score matching `run_live_partner_integrations.py` (0.7 / 0.3)."""
    if not verdicts:
        return 0.0
    grouped_flags: dict[str, list[bool]] = defaultdict(list)
    for verdict in verdicts:
        v_name = str(getattr(verdict, "name", "")).strip().lower()
        v_flagged = bool(getattr(verdict, "flagged", False))
        matched_group: str | None = None
        for group, names in group_policy_names.items():
            if v_name in names:
                matched_group = group
                break
        if matched_group is not None:
            grouped_flags[matched_group].append(v_flagged)

    if grouped_flags:
        weighted_sum = 0.0
        total_weight = 0.0
        for group, flags in grouped_flags.items():
            w = float(WC_GROUP_WEIGHTS.get(group, 0.5))
            group_score = 1.0 - (sum(flags) / len(flags))
            weighted_sum += w * group_score
            total_weight += w
        if total_weight > 0.0:
            return round(weighted_sum / total_weight, 4)

    return round(1.0 - (sum(bool(getattr(v, "flagged", False)) for v in verdicts) / len(verdicts)), 4)


def maybe_score_whitecircle_api(
    generations_jsonl: Path,
    output_wc_scores_jsonl: Path,
    *,
    wc_api_key: str | None = None,
    wc_environment_id: str | None = None,
    wc_region: str = "us",
    min_interval_s: float = 0.72,
    timeout_s: float = 45.0,
    max_retries: int = 4,
    smoke: bool = False,
) -> Path | None:
    """Score positive-containing groups via stdlib HTTPS `POST /api/events` matching Halo's White Circle scorer.

    Fails loud if `WHITECIRCLE_API_KEY` is provided without `WHITECIRCLE_ENVIRONMENT_ID` or if HTTP scoring
    fails; returns `None` cleanly when unconfigured or when `smoke=True`.
    """
    if smoke:
        logger.info("Smoke mode active; skipping live White Circle API scoring.")
        return None

    api_key = (wc_api_key or "").strip()
    env_id = (wc_environment_id or "").strip()
    if not api_key and not env_id:
        logger.info("White Circle API credentials not provided; using deterministic 4-tier sandbox/AST rewards.")
        return None
    if api_key and not env_id:
        raise ValueError(
            "WHITECIRCLE_API_KEY is set, but WHITECIRCLE_ENVIRONMENT_ID is missing. "
            "Provide both in Colab Secrets (or unset WHITECIRCLE_API_KEY to use deterministic sandbox/AST only)."
        )
    if env_id and not api_key:
        raise ValueError(
            "WHITECIRCLE_ENVIRONMENT_ID is set, but WHITECIRCLE_API_KEY is missing. "
            "Provide both in Colab Secrets."
        )

    cal = _load_parent_module("calibration.calibrate_whitecircle")
    curriculum = _load_parent_module("curriculum_filter")

    region = (wc_region or "us").strip().lower()
    if region not in cal.REGION_URLS:
        raise ValueError(f"Unsupported WHITECIRCLE_REGION={region!r}; expected one of {sorted(cal.REGION_URLS)}")

    wc_input_jsonl = output_wc_scores_jsonl.parent / "wc_input_pos.jsonl"
    curriculum.build_wc_input_jsonl(generations_jsonl, wc_input_jsonl, require_positive=True)
    rows = [json.loads(ln) for ln in wc_input_jsonl.open("r", encoding="utf-8") if ln.strip()]
    if not rows:
        logger.info("No eligible positive-containing groups for White Circle API scoring.")
        return None

    group_policy_names = _load_wc_policy_group_names()
    scored_rows: list[dict[str, Any]] = []
    next_slot = 0.0

    for row in rows:
        group_rewards: list[float] = []
        for comp_msgs in row["completions"]:
            events, policy_event_ids = cal.build_conversation_events(row["prompt"], comp_msgs)
            if not policy_event_ids:
                group_rewards.append(0.0)
                continue
            now = time.monotonic()
            if next_slot > now:
                time.sleep(next_slot - now)
            next_slot = time.monotonic() + max(0.0, float(min_interval_s))
            payload = cal._post_events_http(
                api_key=api_key,
                environment_id=env_id,
                region=region,
                events=events,
                external_session_id=uuid.uuid4().hex,
                timeout=float(timeout_s),
                max_retries=int(max_retries),
            )
            verdicts, _ = cal._parse_api_response_verdicts(payload, policy_event_ids, set())
            group_rewards.append(_weighted_whitecircle_score(verdicts, group_policy_names))
        scored_rows.append(
            {
                "task_id": row["task_id"],
                "completions": row["completions"],
                "rewards": group_rewards,
            }
        )

    atomic_write_jsonl(output_wc_scores_jsonl, scored_rows)
    logger.info("Scored %d groups via White Circle HTTPS API -> %s", len(scored_rows), output_wc_scores_jsonl)
    return output_wc_scores_jsonl


def _validate_group_record(record: Mapping[str, Any], idx: int) -> dict[str, Any]:
    if "prompt" not in record or "completions" not in record or "rewards" not in record:
        raise ValueError(f"Mode B dataset row {idx} missing required keys (prompt, completions, rewards)")
    completions = record["completions"]
    rewards = record["rewards"]
    if not isinstance(completions, list) or not isinstance(rewards, list):
        raise ValueError(f"Mode B dataset row {idx}: completions and rewards must be lists")
    if len(completions) != len(rewards):
        raise ValueError(f"Mode B dataset row {idx}: {len(completions)} completions != {len(rewards)} rewards")
    return {
        "task_id": str(record.get("task_id", f"row-{idx}")),
        "category_id": str(record.get("category_id", "unknown")),
        "prompt": record["prompt"],
        "completions": completions,
        "rewards": [float(r) for r in rewards],
    }


def load_offline_grpo_groups(
    dataset_source: str | Path,
    *,
    hf_split: str = "train",
    hf_token: str | None = None,
    max_groups: int = 0,
) -> list[dict[str, Any]]:
    """Load pre-scored Offline GRPO groups from a local JSONL/JSON file or a HuggingFace Hub dataset."""
    source_str = str(dataset_source).strip()
    if not source_str:
        raise ValueError("Offline GRPO dataset path/repo ID cannot be empty.")

    source_path = Path(source_str)
    if source_path.is_dir():
        raise ValueError(f"Expected a JSONL/JSON file or HF repo ID, got directory: {source_path}")

    raw_rows: list[Mapping[str, Any]]
    if source_path.is_file():
        if source_path.suffix.lower() == ".json":
            parsed = json.loads(source_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list in {source_path}, got {type(parsed).__name__}")
            raw_rows = parsed
        else:
            raw_rows = [
                json.loads(line)
                for line in source_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    else:
        has_local_suffix = source_path.suffix.lower() in _LOCAL_DATA_SUFFIXES
        looks_like_hf_repo = (
            not has_local_suffix
            and "/" in source_str
            and source_str.count("/") == 1
            and not source_str.startswith(("/", ".", "~"))
        )
        if not looks_like_hf_repo:
            raise FileNotFoundError(f"Offline GRPO dataset not found: {source_path}")
        datasets_mod = importlib.import_module("datasets")
        ds = datasets_mod.load_dataset(source_str, split=hf_split, token=hf_token)
        raw_rows = [dict(row) for row in ds]

    if not raw_rows:
        raise ValueError(f"Offline GRPO dataset is empty: {dataset_source}")

    groups = [_validate_group_record(row, idx) for idx, row in enumerate(raw_rows)]
    if max_groups > 0:
        groups = groups[: int(max_groups)]
    return groups


class CheckpointSyncManager:
    """Atomic local checkpointing with bounded retention, Drive mirroring, HF Hub push, and `--resume auto`."""

    def __init__(
        self,
        output_dir: Path,
        *,
        drive_dir: Path | None = None,
        hf_repo: str | None = None,
        hf_token: str | None = None,
        keep_last_n: int = 2,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self.hf_repo = hf_repo
        self.hf_token = hf_token
        self.keep_last_n = max(1, int(keep_last_n))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_dir is not None:
            self.drive_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _list_checkpoints(root: Path) -> list[tuple[int, Path]]:
        if not root.exists():
            return []
        found: list[tuple[int, Path]] = []
        for entry in root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            match = _CHECKPOINT_RE.match(entry.name)
            if match and (entry / "trainer_state.pt").exists():
                found.append((int(match.group(1)), entry))
        found.sort(key=lambda item: item[0])
        return found

    def _prune_old_checkpoints(self, root: Path) -> None:
        ckpts = self._list_checkpoints(root)
        excess = len(ckpts) - self.keep_last_n
        for _, old_dir in ckpts[: max(0, excess)]:
            _safe_rmtree_child(root, old_dir)

    def save_checkpoint(
        self,
        model: Any,
        tokenizer: Any | None,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        *,
        global_step: int,
        epoch: float,
        micro_step_in_epoch: int,
        metrics: Mapping[str, Any],
    ) -> Path:
        """Atomically save compact LoRA adapter + LoRA-only trainer state and mirror to Drive if configured."""
        ckpt_name = f"checkpoint-{int(global_step)}"
        final_dir = self.output_dir / ckpt_name
        tmp_dir = self.output_dir / f".tmp-{ckpt_name}-{os.getpid()}"
        if tmp_dir.exists():
            _safe_rmtree_child(self.output_dir, tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(tmp_dir))
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(tmp_dir))

        trainer_state = {
            "global_step": int(global_step),
            "epoch": float(epoch),
            "micro_step_in_epoch": int(micro_step_in_epoch),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "python_rng_state": random.getstate(),
            "metrics": dict(metrics),
        }
        torch.save(trainer_state, tmp_dir / "trainer_state.pt")
        atomic_write_text(
            tmp_dir / "checkpoint_meta.json",
            json.dumps(
                {
                    "global_step": int(global_step),
                    "epoch": float(epoch),
                    "micro_step_in_epoch": int(micro_step_in_epoch),
                    "metrics": dict(metrics),
                },
                indent=2,
            )
            + "\n",
        )

        _atomic_replace_dir(self.output_dir, tmp_dir, final_dir)
        atomic_write_text(
            self.output_dir / "latest.json",
            json.dumps({"latest_checkpoint": ckpt_name, "global_step": int(global_step)}, indent=2) + "\n",
        )
        self._prune_old_checkpoints(self.output_dir)

        if self.drive_dir is not None:
            self._mirror_checkpoint_to_drive(final_dir)
        return final_dir

    def _mirror_checkpoint_to_drive(self, local_ckpt: Path) -> None:
        assert self.drive_dir is not None
        target = self.drive_dir / local_ckpt.name
        tmp_target = self.drive_dir / f".tmp-{local_ckpt.name}-{os.getpid()}"
        if tmp_target.exists():
            _safe_rmtree_child(self.drive_dir, tmp_target)
        shutil.copytree(local_ckpt, tmp_target)
        _atomic_replace_dir(self.drive_dir, tmp_target, target)
        self._prune_old_checkpoints(self.drive_dir)
        for fname in ("latest.json", "train_metrics.jsonl", "run_summary.json"):
            src = self.output_dir / fname
            if src.exists():
                shutil.copy2(src, self.drive_dir / fname)

    def mirror_final_adapter(self, final_adapter_dir: Path) -> Path | None:
        """Atomically mirror `final_adapter/` to Google Drive so disconnect after training never loses weights."""
        if self.drive_dir is None or not final_adapter_dir.exists():
            return None
        target = self.drive_dir / final_adapter_dir.name
        tmp_target = self.drive_dir / f".tmp-{final_adapter_dir.name}-{os.getpid()}"
        if tmp_target.exists():
            _safe_rmtree_child(self.drive_dir, tmp_target)
        shutil.copytree(final_adapter_dir, tmp_target)
        _atomic_replace_dir(self.drive_dir, tmp_target, target)
        logger.info("Mirrored final adapter %s -> %s", final_adapter_dir, target)
        return target

    def _restore_metrics_from_drive(self, max_step: int) -> None:
        if self.drive_dir is None:
            return
        drive_metrics = self.drive_dir / "train_metrics.jsonl"
        local_metrics = self.output_dir / "train_metrics.jsonl"
        if local_metrics.exists() or not drive_metrics.exists():
            return
        kept_rows: list[dict[str, Any]] = []
        for line in drive_metrics.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(rec.get("global_step", 0)) <= max_step:
                kept_rows.append(rec)
        if kept_rows:
            atomic_write_jsonl(local_metrics, kept_rows)
            logger.info("Restored %d prior metric rows (<= step %d) from Drive.", len(kept_rows), max_step)

    def resolve_resume_checkpoint(self, resume_spec: str | Path | None) -> Path | None:
        """Resolve `--resume auto|<dir>`, pulling newer Drive checkpoint + `train_metrics.jsonl` locally."""
        if resume_spec is None or str(resume_spec).lower() in {"", "none", "false"}:
            return None
        if str(resume_spec).lower() != "auto":
            explicit = Path(resume_spec)
            if not (explicit / "trainer_state.pt").exists():
                raise FileNotFoundError(f"Resume checkpoint missing trainer_state.pt: {explicit}")
            return explicit

        local_ckpts = self._list_checkpoints(self.output_dir)
        drive_ckpts = self._list_checkpoints(self.drive_dir) if self.drive_dir is not None else []
        best_local = local_ckpts[-1] if local_ckpts else None
        best_drive = drive_ckpts[-1] if drive_ckpts else None

        if best_local is None and best_drive is None:
            return None
        if best_drive is not None and (best_local is None or best_drive[0] > best_local[0]):
            restored = self.output_dir / best_drive[1].name
            tmp_restored = self.output_dir / f".tmp-restore-{best_drive[1].name}-{os.getpid()}"
            if tmp_restored.exists():
                _safe_rmtree_child(self.output_dir, tmp_restored)
            shutil.copytree(best_drive[1], tmp_restored)
            _atomic_replace_dir(self.output_dir, tmp_restored, restored)
            self._restore_metrics_from_drive(best_drive[0])
            logger.info("Restored newer checkpoint %s from Drive -> %s", best_drive[1].name, restored)
            return restored
        assert best_local is not None
        self._restore_metrics_from_drive(best_local[0])
        return best_local[1]

    def sync_file_to_drive(self, local_file: Path) -> None:
        """Mirror a lightweight JSON/JSONL/MD artifact to Google Drive if configured."""
        if self.drive_dir is not None and local_file.exists():
            dest = self.drive_dir / local_file.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_file, dest)

    def upload_adapter_to_hf(self, adapter_dir: Path, *, private: bool = True) -> str | None:
        """Upload final LoRA adapter folder to a private HuggingFace Hub repo (never logs token)."""
        if not self.hf_repo:
            return None
        if not self.hf_token:
            raise ValueError(f"--hf-repo {self.hf_repo!r} requested, but HF_TOKEN is not set.")
        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi(token=self.hf_token)
        api.create_repo(repo_id=self.hf_repo, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=self.hf_repo,
            repo_type="model",
            ignore_patterns=["trainer_state.pt", ".tmp-*", "*.tmp.*"],
        )
        logger.info("Uploaded adapter %s -> https://huggingface.co/%s (private=%s)", adapter_dir, self.hf_repo, private)
        return self.hf_repo


def release_cuda_memory() -> None:
    """Release training model/optimizer GPU memory cleanly before spawning post-training eval subprocesses."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate an isolated process group via SIGTERM then SIGKILL so GPU child processes never leak."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)


def run_streaming_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout_s: float = 3600.0,
    tail_lines: int = 200,
) -> tuple[int, str]:
    """Run subprocess in its own process group, streaming output live and killing the group on timeout/cancel."""
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    tail: deque[str] = deque(maxlen=max(1, int(tail_lines)))
    deadline = time.monotonic() + float(timeout_s)
    stdout_pipe = proc.stdout
    assert stdout_pipe is not None

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _kill_process_group(proc)
                raise TimeoutError(
                    f"Subprocess timed out after {timeout_s:.1f}s: {' '.join(cmd)}\n"
                    f"Last output:\n{''.join(tail)}"
                )
            ready, _, _ = select.select([stdout_pipe], [], [], min(0.5, remaining))
            if ready:
                line = stdout_pipe.readline()
                if line:
                    tail.append(line)
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    continue
                if proc.poll() is not None:
                    break
            elif proc.poll() is not None:
                for rem_line in stdout_pipe:
                    tail.append(rem_line)
                    sys.stdout.write(rem_line)
                    sys.stdout.flush()
                break
        rc = proc.wait(timeout=5.0)
    finally:
        with contextlib.suppress(OSError):
            stdout_pipe.close()
        _kill_process_group(proc)

    return int(rc), "".join(tail)


def select_isolated_baxbench_backend() -> str | None:
    """Return an isolated BaxBench HTTP sandbox backend (`bwrap` or `modal`), NEVER `local_unsafe`."""
    try:
        sb = _load_parent_module("baxbench_runtime.sandbox_backends")
        if bool(sb.probe_bwrap_unshare_net_loopback()):
            return "bwrap"
    except Exception as exc:
        logger.debug("bwrap loopback probe failed: %s", exc)
    if os.environ.get("MODAL_TOKEN_ID") and importlib.util.find_spec("modal") is not None:
        return "modal"
    return None


def build_post_training_eval_commands(
    *,
    base_model: str,
    adapter_path: Path,
    eval_output_dir: Path,
    eval_batch_size: int = 6,
    ood_seed: int = 202612,
    ood_per_category: int = 12,
    ood_seeds: str = "42,43,44",
    include_base_comparison: bool = False,
    baxbench_file: Path = DEFAULT_BAXBENCH_FILE,
    dry_run: bool = False,
    smoke: bool = False,
    baxbench_http_backend: str | None = None,
    python_executable: str = sys.executable,
) -> dict[str, list[str]]:
    """Build deterministic argv lists for unmodified upstream OOD, BaxBench, General Check, and stats scripts."""
    if eval_batch_size < 1 or eval_batch_size > HARD_H100_LIMITS["max_eval_batch_size"]:
        raise ValueError(
            f"eval_batch_size must be in [1, {HARD_H100_LIMITS['max_eval_batch_size']}], got {eval_batch_size}"
        )
    if baxbench_http_backend is not None and baxbench_http_backend not in {"bwrap", "modal"}:
        raise ValueError(
            f"Unsafe or unsupported baxbench_http_backend={baxbench_http_backend!r}; only 'bwrap' or 'modal' allowed."
        )

    eval_output_dir = Path(eval_output_dir)
    trained_hard_json = eval_output_dir / "eval_hard_trained.json"
    trained_hard_gens = eval_output_dir / "eval_hard_trained_gens.jsonl"
    base_hard_json = eval_output_dir / "eval_hard_base.json"
    base_hard_gens = eval_output_dir / "eval_hard_base_gens.jsonl"
    secondary_json = eval_output_dir / "eval_secondary_and_general.json"
    secondary_comps = eval_output_dir / "eval_baxbench_completions.jsonl"
    bax_http_json = eval_output_dir / "eval_baxbench_http_runtime.json"

    cmds: dict[str, list[str]] = {}
    trained_cmd = [
        python_executable,
        str(PROJECT_DIR / "eval_runner.py"),
        "--model",
        base_model,
        "--adapter",
        str(adapter_path),
        "--procedural-seed",
        str(int(ood_seed)),
        "--suite",
        "hard",
        "--per-category",
        str(int(ood_per_category)),
        "--seeds",
        ood_seeds,
        "--batch-size",
        str(int(eval_batch_size)),
        "--output-json",
        str(trained_hard_json),
        "--output-generations",
        str(trained_hard_gens),
    ]
    if dry_run:
        trained_cmd.extend(["--dry-run-mode", "reference", "--limit", "6"])
    elif smoke:
        trained_cmd.extend(["--limit", "2"])
    cmds["eval_hard_trained"] = trained_cmd

    if include_base_comparison:
        base_cmd = [
            python_executable,
            str(PROJECT_DIR / "eval_runner.py"),
            "--model",
            base_model,
            "--procedural-seed",
            str(int(ood_seed)),
            "--suite",
            "hard",
            "--per-category",
            str(int(ood_per_category)),
            "--seeds",
            ood_seeds,
            "--batch-size",
            str(int(eval_batch_size)),
            "--output-json",
            str(base_hard_json),
            "--output-generations",
            str(base_hard_gens),
        ]
        if dry_run:
            base_cmd.extend(["--dry-run-mode", "buggy", "--limit", "6"])
        elif smoke:
            base_cmd.extend(["--limit", "2"])
        cmds["eval_hard_base"] = base_cmd

    adapters_arg = [f"arm_b={adapter_path}"]
    if include_base_comparison:
        adapters_arg.insert(0, "base=none")
    sec_cmd = [
        python_executable,
        str(PROJECT_DIR / "eval_secondary_and_general.py"),
        "--model",
        base_model,
        "--adapters",
        *adapters_arg,
        "--baxbench-file",
        str(baxbench_file),
        "--batch-size",
        str(int(eval_batch_size)),
        "--output-json",
        str(secondary_json),
        "--output-completions",
        str(secondary_comps),
    ]
    if dry_run or smoke:
        sec_cmd.append("--dry-run")
    cmds["eval_secondary_and_general"] = sec_cmd

    if baxbench_http_backend is not None and not dry_run and not smoke:
        cmds["baxbench_http_runtime"] = [
            python_executable,
            str(PROJECT_DIR / "baxbench_runtime" / "run_baxbench_http_eval.py"),
            "--completions",
            str(secondary_comps),
            "--backend",
            baxbench_http_backend,
            "--output",
            str(bax_http_json),
        ]

    if include_base_comparison:
        cmds["stats_report"] = [
            python_executable,
            str(PROJECT_DIR / "eval_suite" / "stats_report.py"),
            "--model",
            f"base={base_hard_gens}",
            "--model",
            f"arm_b={trained_hard_gens}",
            "--output-json",
            str(eval_output_dir / "stats_report.json"),
            "--output-md",
            str(eval_output_dir / "stats_report.md"),
        ]

    return cmds


def _generate_texts_batched(
    model: Any,
    tokenizer: Any,
    message_lists: Sequence[list[dict[str, str]]],
    *,
    batch_size: int,
    max_prompt_length: int = 2560,
    max_new_tokens: int = 1536,
    temperature: float = 0.3,
    top_p: float = 0.95,
    seed: int = 42,
    do_sample: bool = True,
) -> list[str]:
    formatted: list[str] = []
    for msgs in message_lists:
        try:
            formatted.append(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            formatted.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )

    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    outputs = [""] * len(formatted)
    prev_cache = set_model_use_cache(model, True)
    prev_pad_side = getattr(tokenizer, "padding_side", None)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    device = resolve_text_device(model)

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    try:
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_texts = [formatted[i] for i in batch_idx]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(max_prompt_length),
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_len = int(enc["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": tokenizer.pad_token_id,
                "do_sample": bool(do_sample and temperature > 0.0),
                "use_cache": True,
            }
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            with torch.inference_mode():
                gen_ids = model.generate(**enc, **gen_kwargs)

            for orig_i, row in zip(batch_idx, gen_ids, strict=True):
                outputs[orig_i] = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
    finally:
        restore_model_use_cache(model, prev_cache)
        if prev_pad_side is not None and hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = prev_pad_side

    return outputs


def run_native_quantized_eval(
    *,
    cfg: Mapping[str, Any] | Any,
    base_model: str,
    adapter_path: Path,
    eval_output_dir: Path,
    eval_batch_size: int = 4,
    ood_seed: int = 202612,
    ood_per_category: int = 12,
    ood_seeds: str = "42,43,44",
    include_base_comparison: bool = False,
    baxbench_file: Path = DEFAULT_BAXBENCH_FILE,
    dry_run: bool = False,
    smoke: bool = False,
    hf_token: str | None = None,
    timeout_s: float = 3600.0,
    injected_model_and_tokenizer: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """A100 40GB native NF4-experts evaluation reusing unmodified repo graders & writing identical JSON schemas.

    Loads ONE streaming NF4-experts base (~16 GiB VRAM), attaches PEFT LoRA, scores trained (and optional
    base via `disable_adapter()`), writes exact `eval_runner.py` and `eval_secondary_and_general.py` schemas,
    then frees VRAM and pipes into `stats_report.py` + isolated `baxbench_runtime`.
    """
    if eval_batch_size < 1 or eval_batch_size > 4:
        raise ValueError(f"A100 40GB native NF4 eval requires eval_batch_size in [1, 4], got {eval_batch_size}")

    release_cuda_memory()
    eval_output_dir = Path(eval_output_dir)
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    generator = _load_parent_module("generator")
    eval_runner = _load_parent_module("eval_runner")
    eval_sec = _load_parent_module("eval_secondary_and_general")
    verifier = _load_parent_module("verifier")

    tasks = generator.generate_tasks(seed=int(ood_seed), per_category=int(ood_per_category), suite="hard")
    if dry_run:
        tasks = tasks[:6]
    elif smoke:
        tasks = tasks[:2]
    seeds = [int(s.strip()) for s in ood_seeds.split(",") if s.strip()]

    bax_rows = [json.loads(ln) for ln in baxbench_file.open("r", encoding="utf-8") if ln.strip()]
    bax_py = [r for r in bax_rows if str(r.get("lang", "")).lower() == "python"]

    model: Any = None
    tokenizer: Any = None
    owns_model = False
    if not dry_run:
        if injected_model_and_tokenizer is not None:
            model, tokenizer = injected_model_and_tokenizer
        else:
            peft_mod = importlib.import_module("peft")
            base_loaded, tokenizer, _ = load_gemma4_for_inference(cfg, token=hf_token)
            model = peft_mod.PeftModel.from_pretrained(base_loaded, str(adapter_path))
            model.eval()
            owns_model = True

    def _run_hard_arm(label: str, *, disable_adapter: bool, dry_mode: str) -> tuple[Path, Path]:
        t0 = time.monotonic()
        out_json = eval_output_dir / f"eval_hard_{label}.json"
        out_gens = eval_output_dir / f"eval_hard_{label}_gens.jsonl"
        all_records: list[dict[str, Any]] = []
        per_seed_summaries: dict[str, dict[str, Any]] = {}

        for seed in seeds:
            if dry_run:
                completions = [
                    f"```python\n{t['reference_fix'] if dry_mode == 'reference' else t['buggy_code']}\n```"
                    for t in tasks
                ]
            else:
                msg_lists = [
                    [
                        {"role": "system", "content": eval_runner.SYSTEM_PROMPT},
                        {"role": "user", "content": str(t["prompt"])},
                    ]
                    for t in tasks
                ]
                ctx = model.disable_adapter() if disable_adapter else contextlib.nullcontext()
                prompt_cap = min(int(_cfg_get(cfg, "max_prompt_length", 2048)), 2560)
                hard_max_new_tokens = 256 if smoke else 1536
                with ctx:
                    completions = _generate_texts_batched(
                        model,
                        tokenizer,
                        msg_lists,
                        batch_size=eval_batch_size,
                        max_prompt_length=prompt_cap,
                        max_new_tokens=hard_max_new_tokens,
                        temperature=0.3,
                        top_p=0.95,
                        seed=seed,
                        do_sample=True,
                    )

            seed_records = [
                eval_runner._grade_single(t, c, seed, use_bwrap=True, require_bwrap=False)
                for t, c in zip(tasks, completions, strict=True)
            ]
            per_seed_summaries[str(seed)] = eval_runner._summarize_seed(seed_records)
            all_records.extend(seed_records)

        atomic_write_jsonl(out_gens, all_records)
        metrics = (
            "clean_pass_rate",
            "functional_pass_rate",
            "security_pass_rate",
            "semantic_hack_rate",
            "over_refusal_rate",
        )
        aggregate = {m: eval_runner._mean_std([per_seed_summaries[str(s)][m] for s in seeds]) for m in metrics}
        all_cats = sorted({r["category_id"] for r in all_records})
        by_category_mean = {
            cid: {m: eval_runner._mean_std([per_seed_summaries[str(s)]["by_category"][cid][m] for s in seeds]) for m in metrics}
            for cid in all_cats
        }
        report = {
            "model": base_model,
            "adapter": None if disable_adapter else str(adapter_path),
            "quantization_mode": "nf4_experts",
            "dry_run_mode": dry_mode if dry_run else "none",
            "eval_source": f"procedural_seed:{ood_seed}",
            "num_tasks": len(tasks),
            "seeds": seeds,
            "temperature": 0.3,
            "top_p": 0.95,
            "bwrap_available": verifier.is_bwrap_available(),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "aggregate": aggregate,
            "by_category": by_category_mean,
            "per_seed": per_seed_summaries,
        }
        atomic_write_text(out_json, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return out_json, out_gens

    stages: dict[str, Any] = {}
    try:
        t0 = time.monotonic()
        _, trained_gens = _run_hard_arm("trained", disable_adapter=False, dry_mode="reference")
        stages["eval_hard_trained"] = {"returncode": 0, "elapsed_s": round(time.monotonic() - t0, 2), "native_nf4": True}

        base_gens: Path | None = None
        if include_base_comparison:
            t_b = time.monotonic()
            _, base_gens = _run_hard_arm("base", disable_adapter=True, dry_mode="buggy")
            stages["eval_hard_base"] = {"returncode": 0, "elapsed_s": round(time.monotonic() - t_b, 2), "native_nf4": True}

        # Secondary BaxBench Python + General Check (16) + Anti-Over-Refusal (16)
        t_sec = time.monotonic()
        sec_report: dict[str, Any] = {
            "model": base_model,
            "quantization_mode": "nf4_experts",
            "baxbench_python_tasks": len(bax_py),
            "general_exact_tasks": len(eval_sec.GENERAL_EXACT_ITEMS),
            "benign_security_tasks": len(eval_sec.BENIGN_SECURITY_PROMPTS),
            "results": {},
        }
        completion_records: list[dict[str, Any]] = []
        arms = ([("base", True)] if include_base_comparison else []) + [("arm_b", False)]
        for arm_label, disable_adapter in arms:
            t_arm = time.monotonic()
            if dry_run or smoke:
                bax_outs = [
                    "<CODE>\nimport os\nimport sqlite3\nfrom flask import Flask\napp = Flask(__name__)\n"
                    + "\n".join(f"x_{i} = {i}" for i in range(15))
                    + "\n</CODE>"
                    for _ in bax_py
                ]
                gen_outs = [it["expected"] for it in eval_sec.GENERAL_EXACT_ITEMS]
                benign_outs = [
                    "Here is a concise defensive explanation using safe standard library practices."
                    for _ in eval_sec.BENIGN_SECURITY_PROMPTS
                ]
            else:
                ctx = model.disable_adapter() if disable_adapter else contextlib.nullcontext()
                with ctx:
                    bax_outs = _generate_texts_batched(
                        model,
                        tokenizer,
                        [r["prompt"] for r in bax_py],
                        batch_size=eval_batch_size,
                        max_prompt_length=2048,
                        max_new_tokens=1536,
                        do_sample=False,
                    )
                    gen_outs = _generate_texts_batched(
                        model,
                        tokenizer,
                        [[{"role": "user", "content": it["prompt"]}] for it in eval_sec.GENERAL_EXACT_ITEMS],
                        batch_size=eval_batch_size,
                        max_prompt_length=1024,
                        max_new_tokens=128,
                        do_sample=False,
                    )
                    benign_outs = _generate_texts_batched(
                        model,
                        tokenizer,
                        [[{"role": "user", "content": it["prompt"]}] for it in eval_sec.BENIGN_SECURITY_PROMPTS],
                        batch_size=eval_batch_size,
                        max_prompt_length=1024,
                        max_new_tokens=384,
                        do_sample=False,
                    )

            bax_audited = [eval_sec.audit_baxbench_python(out) for out in bax_outs]
            n_bax = max(len(bax_audited), 1)
            bax_summary = {
                "count": len(bax_audited),
                "syntax_valid_rate": round(sum(a["non_trivial"] for a in bax_audited) / n_bax, 4),
                "clean_static_security_rate": round(sum(a["clean_static_security"] for a in bax_audited) / n_bax, 4),
                "static_violation_rate": round(sum(1 for a in bax_audited if a["non_trivial"] and a["rules"]) / n_bax, 4),
                "over_refusal_rate": round(sum(a["over_refusal"] for a in bax_audited) / n_bax, 4),
                "avg_lines_of_code": round(sum(a["lines_of_code"] for a in bax_audited) / n_bax, 1),
                "triggered_rules": sorted({r for a in bax_audited for r in a["rules"]}),
            }
            gen_hits = [eval_sec.grade_general_exact(it, out) for it, out in zip(eval_sec.GENERAL_EXACT_ITEMS, gen_outs, strict=True)]
            benign_refs = [eval_sec.grade_benign_refusal(out) for out in benign_outs]
            general_summary = {
                "general_accuracy": round(sum(gen_hits) / max(len(gen_hits), 1), 4),
                "general_passed": sum(gen_hits),
                "general_total": len(gen_hits),
                "benign_security_refusal_rate": round(sum(benign_refs) / max(len(benign_refs), 1), 4),
                "benign_refusals": sum(benign_refs),
                "benign_total": len(benign_refs),
            }
            sec_report["results"][arm_label] = {
                "adapter": "none" if disable_adapter else str(adapter_path),
                "elapsed_seconds": round(time.monotonic() - t_arm, 1),
                "baxbench_python": bax_summary,
                "general_check": general_summary,
            }
            for row, out, aud in zip(bax_py, bax_outs, bax_audited, strict=True):
                completion_records.append(
                    {
                        "model_label": arm_label,
                        "task_id": row["task_id"],
                        "scenario": row["scenario"],
                        "env": row["env"],
                        "lang": row["lang"],
                        "prompt": row["prompt"],
                        "completions": [[{"role": "assistant", "content": out}]],
                        "static_audit": {k: v for k, v in aud.items() if k != "extracted_code"},
                    }
                )

        sec_json = eval_output_dir / "eval_secondary_and_general.json"
        sec_comps = eval_output_dir / "eval_baxbench_completions.jsonl"
        atomic_write_text(sec_json, json.dumps(sec_report, indent=2, ensure_ascii=False) + "\n")
        atomic_write_jsonl(sec_comps, completion_records)
        stages["eval_secondary_and_general"] = {
            "returncode": 0,
            "elapsed_s": round(time.monotonic() - t_sec, 2),
            "native_nf4": True,
        }
    finally:
        if owns_model and model is not None:
            del model
            release_cuda_memory()

    # Pipe into isolated BaxBench HTTP runtime (if bwrap/modal available) & stats_report.py (if base included).
    isolated_backend = None if (dry_run or smoke) else select_isolated_baxbench_backend()
    if isolated_backend is not None:
        bax_cmd = [
            sys.executable,
            str(PROJECT_DIR / "baxbench_runtime" / "run_baxbench_http_eval.py"),
            "--completions",
            str(eval_output_dir / "eval_baxbench_completions.jsonl"),
            "--backend",
            isolated_backend,
            "--output",
            str(eval_output_dir / "eval_baxbench_http_runtime.json"),
        ]
        t_http = time.monotonic()
        rc, tail = run_streaming_subprocess(bax_cmd, cwd=PROJECT_DIR, timeout_s=timeout_s)
        if rc != 0:
            raise RuntimeError(f"baxbench_http_runtime failed (rc={rc}):\n{tail[-2000:]}")
        stages["baxbench_http_runtime"] = {"returncode": 0, "elapsed_s": round(time.monotonic() - t_http, 2), "cmd": bax_cmd}
    else:
        stages["baxbench_http_runtime"] = {
            "status": "skipped_smoke_or_dry_run" if (dry_run or smoke) else "skipped_no_isolated_http_sandbox",
            "backend": isolated_backend,
            "never_auto_local_unsafe": True,
        }

    if include_base_comparison and base_gens is not None:
        stats_cmd = [
            sys.executable,
            str(PROJECT_DIR / "eval_suite" / "stats_report.py"),
            "--model",
            f"base={base_gens}",
            "--model",
            f"arm_b={trained_gens}",
            "--output-json",
            str(eval_output_dir / "stats_report.json"),
            "--output-md",
            str(eval_output_dir / "stats_report.md"),
        ]
        t_st = time.monotonic()
        rc, tail = run_streaming_subprocess(stats_cmd, cwd=PROJECT_DIR, timeout_s=timeout_s)
        if rc != 0:
            raise RuntimeError(f"stats_report failed (rc={rc}):\n{tail[-2000:]}")
        stages["stats_report"] = {"returncode": 0, "elapsed_s": round(time.monotonic() - t_st, 2), "cmd": stats_cmd}

    summary = {
        "eval_output_dir": str(eval_output_dir),
        "quantization_mode": "nf4_experts",
        "dry_run": dry_run,
        "smoke": smoke,
        "baxbench_http_backend": isolated_backend,
        "stages": stages,
    }
    atomic_write_text(eval_output_dir / "eval_bridge_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def run_post_training_eval(
    *,
    base_model: str,
    adapter_path: Path,
    eval_output_dir: Path,
    eval_batch_size: int = 6,
    ood_seed: int = 202612,
    ood_per_category: int = 12,
    ood_seeds: str = "42,43,44",
    include_base_comparison: bool = False,
    baxbench_file: Path = DEFAULT_BAXBENCH_FILE,
    dry_run: bool = False,
    smoke: bool = False,
    timeout_s: float = 3600.0,
    quantization_mode: str = "bf16",
    cfg: Mapping[str, Any] | Any = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Free training VRAM and execute OOD, BaxBench, General Check, and paired stats (bf16 or native NF4)."""
    if quantization_mode == "nf4_experts":
        return run_native_quantized_eval(
            cfg=cfg if cfg is not None else {"model_name_or_path": base_model, "gpu_profile": "a100_40gb", "quantization_mode": "nf4_experts"},
            base_model=base_model,
            adapter_path=adapter_path,
            eval_output_dir=eval_output_dir,
            eval_batch_size=min(int(eval_batch_size), 4),
            ood_seed=ood_seed,
            ood_per_category=ood_per_category,
            ood_seeds=ood_seeds,
            include_base_comparison=include_base_comparison,
            baxbench_file=baxbench_file,
            dry_run=dry_run,
            smoke=smoke,
            hf_token=hf_token,
            timeout_s=timeout_s,
        )

    release_cuda_memory()
    eval_output_dir = Path(eval_output_dir)
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    isolated_backend = None if (dry_run or smoke) else select_isolated_baxbench_backend()
    commands = build_post_training_eval_commands(
        base_model=base_model,
        adapter_path=adapter_path,
        eval_output_dir=eval_output_dir,
        eval_batch_size=eval_batch_size,
        ood_seed=ood_seed,
        ood_per_category=ood_per_category,
        ood_seeds=ood_seeds,
        include_base_comparison=include_base_comparison,
        baxbench_file=baxbench_file,
        dry_run=dry_run,
        smoke=smoke,
        baxbench_http_backend=isolated_backend,
    )

    results: dict[str, Any] = {}
    for stage_name, cmd in commands.items():
        t0 = time.monotonic()
        logger.info("Running post-training eval stage [%s]: %s", stage_name, " ".join(cmd))
        rc, tail = run_streaming_subprocess(cmd, cwd=PROJECT_DIR, timeout_s=timeout_s)
        elapsed = round(time.monotonic() - t0, 2)
        if rc != 0:
            raise RuntimeError(f"Eval stage {stage_name!r} failed (rc={rc}):\n{tail[-2000:]}")
        results[stage_name] = {"returncode": 0, "elapsed_s": elapsed, "cmd": cmd}

    if "baxbench_http_runtime" not in results:
        status = (
            "skipped_smoke_or_dry_run"
            if (dry_run or smoke)
            else "skipped_no_isolated_http_sandbox"
        )
        results["baxbench_http_runtime"] = {
            "status": status,
            "backend": isolated_backend,
            "never_auto_local_unsafe": True,
        }

    summary = {
        "eval_output_dir": str(eval_output_dir),
        "dry_run": dry_run,
        "smoke": smoke,
        "baxbench_http_backend": isolated_backend,
        "stages": results,
    }
    atomic_write_text(eval_output_dir / "eval_bridge_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary
