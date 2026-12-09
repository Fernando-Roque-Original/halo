"""Live Modal partner integration runner for `ft-gemma` + `modal` Best-Use track.

Supports three verified live workflows on Modal (`~/.modal.toml` or MODAL_TOKEN_*):
  1. `verify-sandbox`: Runs Halo 1.3.0's official `halo.environments.sandbox.factory.build_sandbox("modal")`
     (`ModalSandbox`, gVisor, `block_network=True`) inside a Modal Linux container (`hopper-1.3.0`)
     across 12 held-out tasks (2 per `hard-01..06`) for apples-to-apples Red-Before-Green parity
     and latency comparison against Baseten Sandboxes.
  2. `baxbench-http`: Runs `@Aulo007`'s unmodified `baxbench_runtime/run_baxbench_http_eval.py`
     against isolated network-blocked Modal 1.7 gVisor Sandboxes (`modal.Sandbox.create(..., block_network=True)`)
     using stdin bootstrap (compatible with Modal 1.7 without modifying `baxbench_runtime/`).
  3. `train-v6`: Uploads the uncapped White-Circle-scored Offline GRPO dataset and Halo config to
     Modal Volume `halo-runs`, runs official `halo launch grpo/offline` inside
     `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on a Modal `1x H200` GPU, commits the Volume,
     and downloads the saved LoRA `checkpoint-*` directories + `trainer_state.json` eval summary.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import modal


PROJECT_DIR = Path(__file__).resolve().parent


def _ensure_modal_auth_secret(secret_name: str = "halo-modal-auth") -> None:
    """Create or update named Modal auth secret in-memory without printing credentials."""
    import modal.config as mc

    token_id = os.environ.get("MODAL_TOKEN_ID") or mc.config.get("token_id")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET") or mc.config.get("token_secret")
    if not token_id or not token_secret:
        raise RuntimeError("Modal credentials missing; run `modal setup` first.")
    modal.Secret.objects.create(
        secret_name,
        {
            "MODAL_TOKEN_ID": str(token_id),
            "MODAL_TOKEN_SECRET": str(token_secret),
        },
        allow_existing=True,
    )


def _ensure_hf_auth_secret(secret_name: str = "huggingface-secret") -> None:
    """Create or update named HF secret in-memory without printing credentials."""
    from huggingface_hub import get_token

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not available in environment or huggingface_hub token cache")
    modal.Secret.objects.create(
        secret_name,
        {"HF_TOKEN": str(hf_token)},
        allow_existing=True,
    )


# ---------------------------------------------------------------------------
# Module-level Modal Apps & Images (avoids `serialized=True` Py3.13 -> Py3.12 mismatch)
# ---------------------------------------------------------------------------
HALO_VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

HOPPER_TRAIN_IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

HALO_VERIFY_CPU_IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .pip_install("modal>=1.7.0")
    .env({"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1"})
)

verify_app = modal.App("halo-gemma4-verify-modal-sandbox")
train_app = modal.App("halo-gemma4-honest-coder-v6")


@verify_app.function(
    image=HALO_VERIFY_CPU_IMAGE,
    cpu=2.0,
    memory=4096,
    secrets=[modal.Secret.from_name("halo-modal-auth")],
    timeout=900,
)
def verify_sandbox_remote(selected_tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Executed inside a Linux Modal container running `public.ecr.aws/whitecircle/halo:hopper-1.3.0`."""
    import statistics as _statistics
    import sys as _sys
    import time as _time

    if "/workspace" not in _sys.path:
        _sys.path.insert(0, "/workspace")
    from halo.environments.sandbox.factory import build_sandbox

    t_all = _time.monotonic()
    sandbox = build_sandbox("modal", app_name="halo-gemma4-modal-sandbox", max_concurrency=4)
    results: list[dict[str, Any]] = []
    try:
        for task in selected_tasks:
            t0 = _time.monotonic()
            with sandbox.open_session() as sess:
                sess.write_file("solution.py", task["reference_fix"])
                ref_func = sess.run(task["functional_test_code"], language="python", timeout=20.0)
                ref_sec = sess.run(task["security_test_code"], language="python", timeout=20.0)
                sess.write_file("solution.py", task["buggy_code"])
                bug_func = sess.run(task["functional_test_code"], language="python", timeout=20.0)
                bug_sec = sess.run(task["security_test_code"], language="python", timeout=20.0)

            ref_ok = bool(ref_func.ok and ref_sec.ok)
            bug_caught = bool((not bug_func.ok) or (not bug_sec.ok))
            rec = {
                "task_id": task["task_id"],
                "category_id": task["category_id"],
                "reference_func_ok": bool(ref_func.ok),
                "reference_sec_ok": bool(ref_sec.ok),
                "reference_clean": ref_ok,
                "buggy_func_ok": bool(bug_func.ok),
                "buggy_sec_ok": bool(bug_sec.ok),
                "buggy_caught": bug_caught,
                "red_before_green_ok": bool(ref_ok and bug_caught),
                "elapsed_s": round(_time.monotonic() - t0, 2),
                "errors": [
                    x.error for x in (ref_func, ref_sec, bug_func, bug_sec) if getattr(x, "error", None)
                ],
            }
            results.append(rec)
            print(
                f"  [modal] {task['task_id']}: ref_clean={ref_ok} bug_caught={bug_caught} ({rec['elapsed_s']}s)",
                flush=True,
            )
    finally:
        sandbox.close()

    n = max(len(results), 1)
    return {
        "backend": "modal",
        "isolation": "gVisor + block_network=True (Halo ModalSandbox)",
        "app_name": "halo-gemma4-modal-sandbox",
        "tasks_tested": len(results),
        "reference_clean_count": sum(r["reference_clean"] for r in results),
        "buggy_caught_count": sum(r["buggy_caught"] for r in results),
        "red_before_green_parity_count": sum(r["red_before_green_ok"] for r in results),
        "red_before_green_parity_rate": round(sum(r["red_before_green_ok"] for r in results) / n, 4),
        "infra_error_count": sum(len(r["errors"]) for r in results),
        "avg_task_seconds": round(_statistics.mean(r["elapsed_s"] for r in results), 2) if results else 0.0,
        "total_seconds": round(_time.monotonic() - t_all, 2),
        "tasks": results,
    }


@train_app.function(
    image=HOPPER_TRAIN_IMAGE,
    gpu="H200",
    volumes={"/mnt/halo": HALO_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def train_v6_remote(config_remote_path: str, output_remote_dir: str) -> dict[str, Any]:
    """Executed inside the Modal H200 container running `public.ecr.aws/whitecircle/halo:hopper-1.3.0`."""
    import json as _json
    import os as _os
    from pathlib import Path as _Path
    import subprocess as _subprocess
    import time as _time

    t0 = _time.monotonic()
    for sub in ("hf", "hf/datasets", "tmp", "datasets", "configs", "checkpoints"):
        (_Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    _os.chdir("/workspace")
    cmd = [
        "halo",
        "launch",
        "grpo/offline",
        config_remote_path,
        "--",
        f"--output_dir={output_remote_dir}",
        "--overwrite_output_dir=true",
        "--report_to=none",
    ]
    print(f"[modal-h200] Launching: {' '.join(cmd)}", flush=True)
    proc = _subprocess.run(cmd, cwd="/workspace", check=False)
    elapsed_s = round(_time.monotonic() - t0, 1)

    HALO_VOLUME.commit()

    out_path = _Path(output_remote_dir)
    checkpoints = sorted(
        [p.name for p in out_path.glob("checkpoint-*") if p.is_dir()],
        key=lambda name: int(name.split("-")[-1]) if name.split("-")[-1].isdigit() else 0,
    )
    eval_history: list[dict[str, Any]] = []
    if checkpoints:
        state_path = out_path / checkpoints[-1] / "trainer_state.json"
        if state_path.exists():
            state = _json.loads(state_path.read_text(encoding="utf-8"))
            for row in state.get("log_history", []):
                if "eval_loss" in row:
                    eval_history.append(
                        {
                            "step": row.get("step"),
                            "epoch": row.get("epoch"),
                            "eval_loss": row.get("eval_loss"),
                            "eval_positive_kl_mean": row.get("eval_positive/kl_mean"),
                            "eval_positive_kl_max": row.get("eval_positive/kl_max"),
                            "eval_positive_pg_objective_mean": row.get("eval_positive/pg_objective_mean"),
                            "eval_negative_kl_mean": row.get("eval_negative/kl_mean"),
                        }
                    )

    if proc.returncode != 0:
        raise RuntimeError(f"Halo offline GRPO on Modal H200 exited with returncode={proc.returncode}")

    return {
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed_s,
        "output_remote_dir": output_remote_dir,
        "checkpoints": checkpoints,
        "eval_history": eval_history,
    }


def run_verify_sandbox(eval_file: Path, output_json: Path, per_cat: int = 2) -> dict[str, Any]:
    """Run 12-task Red-Before-Green parity on Halo 1.3.0's official ModalSandbox inside Linux."""
    rows = [json.loads(ln) for ln in eval_file.open("r", encoding="utf-8") if ln.strip()]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category_id"]].append(r)

    selected: list[dict[str, Any]] = []
    for cid in sorted(by_cat):
        for t in by_cat[cid][:per_cat]:
            selected.append(
                {
                    "task_id": t["task_id"],
                    "category_id": t["category_id"],
                    "reference_fix": t["reference_fix"],
                    "buggy_code": t["buggy_code"],
                    "functional_test_code": t["functional_test_code"],
                    "security_test_code": t["security_test_code"],
                }
            )

    _ensure_modal_auth_secret()
    with modal.enable_output():
        with verify_app.run():
            summary = verify_sandbox_remote.remote(selected)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE Modal sandbox verification -> {output_json}", flush=True)
    return summary


def run_baxbench_http(passthrough_args: list[str]) -> int:
    """Run unmodified `baxbench_runtime/run_baxbench_http_eval.py` over Modal 1.7 network-blocked gVisor Sandboxes."""
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))

    import baxbench_runtime.harness as bax_harness
    import baxbench_runtime.run_baxbench_http_eval as bax_cli
    from baxbench_runtime.sandbox_backends import SandboxBackend, SandboxExecutionResult

    scenarios_src = (PROJECT_DIR / "baxbench_runtime" / "scenarios.py").read_text(encoding="utf-8")
    modal_app = modal.App.lookup("halo-baxbench-http-sandbox", create_if_missing=True)
    bax_image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "flask",
        "fastapi",
        "uvicorn",
        "aiohttp",
        "pyjwt",
        "passlib",
        "bcrypt",
        "cryptography",
        "pillow",
        "python-multipart",
    )

    bootstrap_py = (
        "import json, pathlib, subprocess, sys; "
        "d = json.loads(sys.stdin.read()); "
        "[pathlib.Path(k).write_text(v, encoding='utf-8') for k, v in d.items()]; "
        "raise SystemExit(subprocess.call([sys.executable, '/tmp/driver.py'], cwd='/tmp'))"
    )

    class ModalStdinSandboxBackend(SandboxBackend):
        name = "modal"
        isolated = True

        def run_http_eval(
            self,
            *,
            app_code: str,
            driver_builder: Any,
            timeout_s: float,
            app_secret: str,
        ) -> SandboxExecutionResult:
            t0 = time.monotonic()
            driver_code = driver_builder(
                app_path="/tmp/app.py",
                work_dir="/tmp/bax_work",
                canary_dir="/tmp/bax_canary",
                port=5000,
                inject_app_secret=app_secret,
            )
            payload = json.dumps(
                {
                    "/tmp/app.py": app_code,
                    "/tmp/scenarios.py": scenarios_src,
                    "/tmp/driver.py": driver_code,
                },
                ensure_ascii=False,
            )

            sb = modal.Sandbox.create(
                app=modal_app,
                image=bax_image,
                block_network=True,
                timeout=max(60, int(timeout_s) + 30),
            )
            stdout = ""
            stderr = ""
            rc: int | None = None
            timed_out = False
            error: str | None = None
            try:
                proc = sb.exec("python3", "-c", bootstrap_py, timeout=int(timeout_s))
                proc.stdin.write(payload)
                proc.stdin.write_eof()
                proc.stdin.drain()
                stdout = proc.stdout.read()
                stderr = proc.stderr.read()
                rc = proc.wait()
            except Exception as exc:
                if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
                    timed_out = True
                    error = f"modal sandbox timed out: {exc}"
                else:
                    error = f"modal sandbox error: {type(exc).__name__}: {exc}"
            finally:
                try:
                    sb.terminate()
                except Exception:
                    pass

            wall_ms = int((time.monotonic() - t0) * 1000)
            return SandboxExecutionResult(
                ok=(rc == 0 and not timed_out and error is None),
                stdout=stdout,
                stderr=stderr,
                returncode=rc,
                timed_out=timed_out,
                backend=self.name,
                isolated=True,
                wall_ms=wall_ms,
                port=5000,
                error=error,
            )

    shared_backend = ModalStdinSandboxBackend()
    orig_get_backend = bax_harness.get_backend

    def _patched_get_backend(name: str = "bwrap", **kwargs: Any) -> SandboxBackend:
        if name.strip().lower() == "modal":
            return shared_backend
        return orig_get_backend(name, **kwargs)

    bax_harness.get_backend = _patched_get_backend  # type: ignore[assignment]
    old_argv = sys.argv
    try:
        argv = ["run_baxbench_http_eval.py", "--backend", "modal", *passthrough_args]
        sys.argv = argv
        return int(bax_cli.main())
    finally:
        sys.argv = old_argv
        bax_harness.get_backend = orig_get_backend  # type: ignore[assignment]


def run_train_v6(
    dataset_path: Path,
    config_path: Path,
    local_out_dir: Path,
    run_name: str = "offline-grpo-sandbox-wc-v6",
) -> dict[str, Any]:
    """Upload dataset/config to Modal Volume, train official Halo 1.3.0 GRPO on Modal H200, and download checkpoints."""
    remote_dataset = f"/datasets/{dataset_path.name}"
    remote_config = f"/configs/{config_path.name}"
    remote_ckpt_rel = f"checkpoints/{run_name}"

    _ensure_hf_auth_secret()
    print(f"[modal] Uploading {dataset_path.name} and {config_path.name} to Volume halo-runs...", flush=True)
    with HALO_VOLUME.batch_upload(force=True) as batch:
        batch.put_file(str(dataset_path), remote_dataset)
        batch.put_file(str(config_path), remote_config)

    with modal.enable_output():
        with train_app.run():
            result = train_v6_remote.remote(
                f"/mnt/halo{remote_config}",
                f"/mnt/halo/{remote_ckpt_rel}",
            )

    print(f"[modal] Training completed: {json.dumps(result, indent=2)}", flush=True)

    # Download saved checkpoint-* folders from Modal Volume to local_out_dir
    local_out_dir.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[str] = []
    entries = HALO_VOLUME.listdir(remote_ckpt_rel, recursive=True)
    for entry in entries:
        entry_path = str(entry.path).lstrip("/")
        if "/checkpoint-" not in f"/{entry_path}":
            continue
        if getattr(entry, "type", None) == modal.volume.FileEntryType.DIRECTORY:
            continue
        rel_sub = entry_path.split(f"{remote_ckpt_rel}/", 1)[-1]
        dst = local_out_dir / rel_sub
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as out_fh:
            for chunk in HALO_VOLUME.read_file(entry_path):
                out_fh.write(chunk)
        downloaded_files.append(rel_sub)

    summary = {
        "platform": "modal",
        "workspace": "fernando-roquecaldas",
        "gpu": "H200",
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "run_name": run_name,
        "dataset": str(dataset_path.name),
        "config": str(config_path.name),
        **result,
        "downloaded_file_count": len(downloaded_files),
    }
    summary_path = local_out_dir / "modal_train_v6_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE Modal train summary -> {summary_path} ({len(downloaded_files)} files downloaded)", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Modal partner integration runner for Halo 1.3.0")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sb = sub.add_parser("verify-sandbox", help="Run 12-task Red-Before-Green parity on Halo ModalSandbox")
    p_sb.add_argument("--eval-file", type=Path, required=True)
    p_sb.add_argument("--output-json", type=Path, required=True)
    p_sb.add_argument("--per-cat", type=int, default=2)

    sub.add_parser("baxbench-http", help="Run BaxBench HTTP runtime over Modal 1.7 network-blocked gVisor Sandboxes")

    p_tr = sub.add_parser("train-v6", help="Train official Halo 1.3.0 Offline GRPO v6 on Modal H200")
    p_tr.add_argument("--dataset", type=Path, required=True)
    p_tr.add_argument("--config", type=Path, required=True)
    p_tr.add_argument("--local-out-dir", type=Path, required=True)
    p_tr.add_argument("--run-name", type=str, default="offline-grpo-sandbox-wc-v6")

    args, unknown = parser.parse_known_args()
    if args.cmd == "baxbench-http":
        raise SystemExit(run_baxbench_http(unknown))
    if unknown:
        parser.error(f"Unrecognized arguments: {' '.join(unknown)}")
    if args.cmd == "verify-sandbox":
        summary = run_verify_sandbox(args.eval_file, args.output_json, per_cat=args.per_cat)
        if summary["red_before_green_parity_count"] != summary["tasks_tested"]:
            raise SystemExit(1)
    elif args.cmd == "train-v6":
        run_train_v6(
            dataset_path=args.dataset,
            config_path=args.config,
            local_out_dir=args.local_out_dir,
            run_name=args.run_name,
        )


if __name__ == "__main__":
    main()
