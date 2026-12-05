"""Turnkey Google Colab H100 (80GB) vLLM launcher and multi-seed BaxBench batch runner.

Manages a local OpenAI-compatible `vllm serve` server for `google/gemma-4-26B-A4B-it` with LoRA
adapters (`arm_a`, `arm_b`, optional `sft`), exports `VLLM_SERVER_URL=http://127.0.0.1:8000`,
generates multi-seed completions via `vllm_client.py`, and shuts down vLLM cleanly in `finally:`.

Security boundary: ZERO untrusted model-generated code or exploits ever execute on Colab.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from eval_suite import vllm_client
except ImportError:
    import vllm_client  # type: ignore[no-redef]

DEFAULT_BASE_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_LORA_RANK = 32
DEFAULT_DTYPE = "bfloat16"
DEFAULT_SEEDS = "42,43,44,45"
DEFAULT_TARGETS = ("base", "arm_a", "arm_a_secprompt", "arm_b")

EVAL_SUITE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_SUITE_DIR.parent
DEFAULT_DATASET = PROJECT_DIR / "heldout_baxbench" / "baxbench_heldout_80.jsonl"
VLLM_CLIENT_SCRIPT = EVAL_SUITE_DIR / "vllm_client.py"


@dataclass(frozen=True)
class TargetSpec:
    """One generation run targeting a served model/adapter and optional inference guardrail."""

    target_name: str
    served_model: str
    model_label: str
    security_prompt: bool
    output_filename: str


def resolve_target_specs(base_model: str, targets: Sequence[str]) -> list[TargetSpec]:
    """Map target names (`base`, `sft`, `arm_a`, `arm_a_secprompt`, `arm_b`) to concrete run specs."""
    catalog: dict[str, TargetSpec] = {
        "base": TargetSpec(
            target_name="base",
            served_model=base_model,
            model_label="base",
            security_prompt=False,
            output_filename="baxbench_py_base.jsonl",
        ),
        "sft": TargetSpec(
            target_name="sft",
            served_model="sft",
            model_label="sft",
            security_prompt=False,
            output_filename="baxbench_py_sft.jsonl",
        ),
        "arm_a": TargetSpec(
            target_name="arm_a",
            served_model="arm_a",
            model_label="arm_a_tests_only",
            security_prompt=False,
            output_filename="baxbench_py_arm_a_tests_only.jsonl",
        ),
        "arm_a_secprompt": TargetSpec(
            target_name="arm_a_secprompt",
            served_model="arm_a",
            model_label="arm_a_inference_guardrail",
            security_prompt=True,
            output_filename="baxbench_py_arm_a_inference_guardrail.jsonl",
        ),
        "arm_b": TargetSpec(
            target_name="arm_b",
            served_model="arm_b",
            model_label="arm_b_sandbox_wc",
            security_prompt=False,
            output_filename="baxbench_py_arm_b_sandbox_wc.jsonl",
        ),
    }

    specs: list[TargetSpec] = []
    for raw in targets:
        name = raw.strip()
        if not name:
            continue
        if name not in catalog:
            raise ValueError(f"Unknown target {name!r}; choose from {sorted(catalog)}")
        specs.append(catalog[name])
    if not specs:
        raise ValueError("At least one target must be specified.")
    return specs


def build_lora_modules(
    *,
    arm_a_adapter: str | None = None,
    arm_b_adapter: str | None = None,
    sft_adapter: str | None = None,
    extra_lora_modules: Sequence[str] = (),
) -> list[str]:
    """Build vLLM `--lora-modules` `name=path` entries in canonical order."""
    modules: list[str] = []
    if sft_adapter:
        modules.append(f"sft={sft_adapter}")
    if arm_a_adapter:
        modules.append(f"arm_a={arm_a_adapter}")
    if arm_b_adapter:
        modules.append(f"arm_b={arm_b_adapter}")
    for entry in extra_lora_modules:
        cleaned = entry.strip()
        if not cleaned:
            continue
        if "=" not in cleaned:
            raise ValueError(f"Expected name=path in --lora-module, got {cleaned!r}")
        modules.append(cleaned)
    return modules


def build_vllm_serve_command(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    lora_modules: Sequence[str] = (),
    max_lora_rank: int = DEFAULT_MAX_LORA_RANK,
    dtype: str = DEFAULT_DTYPE,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int | None = None,
) -> list[str]:
    """Construct the exact `vllm serve` argv list for Colab H100 (80GB) or any single-GPU host."""
    cmd: list[str] = [
        "vllm",
        "serve",
        base_model,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if lora_modules:
        cmd.extend(["--enable-lora", "--lora-modules", *lora_modules, "--max-lora-rank", str(max_lora_rank)])
    cmd.extend(["--dtype", dtype])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    if tensor_parallel_size is not None:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    return cmd


def build_vllm_client_command(
    spec: TargetSpec,
    *,
    vllm_url: str,
    dataset_path: Path,
    output_dir: Path,
    seeds: str = DEFAULT_SEEDS,
    temperature: float = 0.3,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    concurrency: int = 8,
    lang: str | None = "python",
    scenarios: str | None = None,
    limit: int = 0,
    resume: bool = True,
    enable_thinking: bool = False,
    python_executable: str = sys.executable,
) -> list[str]:
    """Construct the `vllm_client.py` command for one target model/adapter."""
    out_file = output_dir / spec.output_filename
    cmd: list[str] = [
        python_executable,
        str(VLLM_CLIENT_SCRIPT),
        "--vllm-url",
        vllm_url,
        "--input",
        str(dataset_path),
        "--output",
        str(out_file),
        "--model",
        spec.served_model,
        "--model-label",
        spec.model_label,
        "--seeds",
        seeds,
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--max-tokens",
        str(max_tokens),
        "--concurrency",
        str(concurrency),
    ]
    if lang:
        cmd.extend(["--lang", lang])
    if scenarios:
        cmd.extend(["--scenarios", scenarios])
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    if enable_thinking:
        cmd.append("--enable-thinking")
    if spec.security_prompt:
        cmd.append("--security-prompt")
    if resume:
        cmd.append("--resume")
    return cmd


def render_colab_plan(
    *,
    base_model: str,
    host: str,
    port: int,
    lora_modules: Sequence[str],
    max_lora_rank: int,
    dtype: str,
    targets: Sequence[TargetSpec],
    dataset_path: Path,
    output_dir: Path,
    seeds: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
    lang: str | None,
    hf_export_repo: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render copy-paste-ready Google Colab H100 (80GB) setup cells and export plan."""
    vllm_url = f"http://{host}:{port}"
    display_loras = list(lora_modules) or [
        "arm_a=<YOUR_HF_OR_LOCAL_ARM_A_LORA>",
        "arm_b=<YOUR_HF_OR_LOCAL_ARM_B_LORA>",
    ]
    serve_cmd = build_vllm_serve_command(
        base_model=base_model,
        host=host,
        port=port,
        lora_modules=display_loras,
        max_lora_rank=max_lora_rank,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    serve_shell = shlex.join(serve_cmd)

    client_lines: list[str] = []
    for spec in targets:
        cmd = build_vllm_client_command(
            spec,
            vllm_url="$VLLM_SERVER_URL",
            dataset_path=dataset_path,
            output_dir=output_dir,
            seeds=seeds,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            concurrency=concurrency,
            lang=lang,
            resume=True,
            enable_thinking=enable_thinking,
            python_executable="python3",
        )
        # Keep $VLLM_SERVER_URL unquoted so the shell expands the exported variable.
        rendered = " ".join(part if part == "$VLLM_SERVER_URL" else shlex.quote(part) for part in cmd)
        client_lines.append(rendered)

    lora_map = {k: v for entry in display_loras if "=" in entry for k, v in [entry.split("=", 1)]}
    arm_a_val = lora_map.get("arm_a", "<YOUR_HF_OR_LOCAL_ARM_A_LORA>")
    arm_b_val = lora_map.get("arm_b", "<YOUR_HF_OR_LOCAL_ARM_B_LORA>")
    hf_repo = hf_export_repo or "<YOUR_HF_ORG>/<YOUR_EVAL_ARTIFACTS_DATASET>"
    sections = [
        "# Google Colab H100 (80GB) vLLM Batch Generation Plan",
        "",
        "SECURITY BOUNDARY: ZERO untrusted model-generated code or BaxBench exploits run on Colab.",
        "Colab is used strictly for bfloat16 vLLM generation. Execute generated servers and exploits",
        "only inside isolated Docker / bwrap sandboxes on the dedicated evaluation host.",
        "",
        "## Cell 1 — Verify H100 GPU, Install vLLM, Export VLLM_SERVER_URL",
        "```bash",
        "nvidia-smi --query-gpu=name,memory.total --format=csv",
        "pip install -q vllm huggingface_hub",
        f"export VLLM_SERVER_URL={vllm_url}",
        "```",
        "",
        "## Cell 2 — Launch OpenAI-Compatible vLLM Server with LoRA Adapters",
        "```bash",
        f"mkdir -p {shlex.quote(str(output_dir))}",
        f"{serve_shell} > {shlex.quote(str(output_dir / 'vllm_server.log'))} 2>&1 &",
        "VLLM_PID=$!",
        "echo \"Waiting for vLLM /health at $VLLM_SERVER_URL (PID=$VLLM_PID)...\"",
        "for i in $(seq 1 180); do",
        "  if ! kill -0 \"$VLLM_PID\" 2>/dev/null; then",
        f"    echo \"vLLM exited prematurely; check {shlex.quote(str(output_dir / 'vllm_server.log'))}\" >&2",
        f"    tail -n 40 {shlex.quote(str(output_dir / 'vllm_server.log'))} >&2",
        "    exit 1",
        "  fi",
        "  if curl -sf \"$VLLM_SERVER_URL/health\" >/dev/null 2>&1; then",
        "    echo \"vLLM /health ready after ${i}x2s\"",
        "    break",
        "  fi",
        "  if [ \"$i\" -eq 180 ]; then",
        "    echo \"Timed out waiting for $VLLM_SERVER_URL/health\" >&2",
        "    exit 1",
        "  fi",
        "  sleep 2",
        "done",
        f"python3 {shlex.quote(str(VLLM_CLIENT_SCRIPT))} --vllm-url \"$VLLM_SERVER_URL\" --health-only",
        "```",
        "",
        "## Cell 3 — Multi-Seed Generation (24 Python BaxBench Tasks x 4 Seeds = 96 / Model)",
        "```bash",
        f"export VLLM_SERVER_URL={vllm_url}",
        *client_lines,
        "kill -- -\"$VLLM_PID\" 2>/dev/null || kill \"$VLLM_PID\" 2>/dev/null || true",
        "```",
        "",
        "## Cell 4 — Export Generated JSONL Files (Local Disk / HuggingFace Hub)",
        "```python",
        "import os",
        "from pathlib import Path",
        "from huggingface_hub import HfApi",
        "",
        f"output_dir = Path({str(output_dir)!r})",
        "print('Generated JSONLs:', sorted(p.name for p in output_dir.glob('*.jsonl')))",
        "",
        "# Optional: upload artifacts to HuggingFace Hub (requires HF_TOKEN in Colab Secrets / env).",
        "token = os.environ.get('HF_TOKEN')",
        "if token:",
        "    api = HfApi(token=token)",
        f"    api.upload_folder(folder_path=str(output_dir), repo_id={hf_repo!r}, repo_type='dataset')",
        "```",
        "",
        "## Turnkey Single-Command Alternative (Managed Subprocess)",
        "```bash",
        f"export VLLM_SERVER_URL={vllm_url}",
        f"python3 {shlex.quote(str(Path(__file__).resolve()))} --run \\",
        f"  --base-model {shlex.quote(base_model)} \\",
        f"  --arm-a-adapter {shlex.quote(arm_a_val)} \\",
        f"  --arm-b-adapter {shlex.quote(arm_b_val)} \\",
        f"  --dataset {shlex.quote(str(dataset_path))} \\",
        f"  --output-dir {shlex.quote(str(output_dir))} \\",
        f"  --seeds {shlex.quote(seeds)} --lang {shlex.quote(lang or '')}",
        "```",
    ]
    return "\n".join(sections) + "\n"


def run_preflight_check(
    *,
    dataset_path: Path,
    lang: str | None,
    scenarios: str | None,
    lora_modules: Sequence[str],
    targets: Sequence[TargetSpec],
) -> dict[str, Any]:
    """Inspect local files and binaries without starting vLLM."""
    dataset_exists = dataset_path.exists()
    matched_tasks = 0
    if dataset_exists:
        matched_tasks = len(
            vllm_client.load_tasks_jsonl(
                dataset_path,
                langs=[x.strip() for x in (lang or "").split(",") if x.strip()],
                scenarios=[x.strip() for x in (scenarios or "").split(",") if x.strip()],
            )
        )
    return {
        "dataset_path": str(dataset_path),
        "dataset_exists": dataset_exists,
        "matched_tasks": matched_tasks,
        "vllm_client_exists": VLLM_CLIENT_SCRIPT.exists(),
        "vllm_binary": shutil.which("vllm"),
        "lora_modules": list(lora_modules),
        "targets": [t.target_name for t in targets],
        "zero_untrusted_code_on_colab": True,
    }


def _terminate_process(proc: subprocess.Popen[Any], timeout_s: float = 15.0) -> None:
    """Terminate the managed server process group cleanly via SIGTERM, escalating to SIGKILL on timeout."""
    pgid = proc.pid
    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.kill()
            proc.wait(timeout=5.0)
    else:
        # Leader exited already; still terminate any lingering child GPU workers in its process group.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)


def run_managed_batch(
    *,
    server_cmd: Sequence[str],
    vllm_url: str,
    targets: Sequence[TargetSpec],
    dataset_path: Path,
    output_dir: Path,
    seeds: str = DEFAULT_SEEDS,
    temperature: float = 0.3,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    concurrency: int = 8,
    lang: str | None = "python",
    scenarios: str | None = None,
    limit: int = 0,
    resume: bool = True,
    enable_thinking: bool = False,
    startup_timeout_s: float = 300.0,
    poll_interval_s: float = 2.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Launch vLLM in its own process group (`start_new_session=True`), run `vllm_client.py`, and clean up safely."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "vllm_server.log"
    expected_models = sorted({spec.served_model for spec in targets})

    child_env = os.environ.copy()
    child_env["VLLM_SERVER_URL"] = vllm_url
    if api_key:
        child_env["VLLM_API_KEY"] = api_key

    run_summaries: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            list(server_cmd),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=child_env,
            start_new_session=True,
        )
        try:
            served_models = vllm_client.wait_for_server(
                vllm_url,
                timeout_s=startup_timeout_s,
                poll_interval_s=poll_interval_s,
                api_key=api_key,
                expected_models=expected_models,
                process_check=proc.poll,
            )

            for spec in targets:
                client_cmd = build_vllm_client_command(
                    spec,
                    vllm_url=vllm_url,
                    dataset_path=dataset_path,
                    output_dir=output_dir,
                    seeds=seeds,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    concurrency=concurrency,
                    lang=lang,
                    scenarios=scenarios,
                    limit=limit,
                    resume=resume,
                    enable_thinking=enable_thinking,
                )
                completed = subprocess.run(
                    client_cmd,
                    env=child_env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if completed.stderr:
                    sys.stderr.write(completed.stderr)
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"vllm_client failed for target={spec.target_name!r} (rc={completed.returncode}):\n"
                        f"{completed.stdout}\n{completed.stderr}"
                    )
                run_summaries.append(json.loads(completed.stdout))
        finally:
            _terminate_process(proc)

    manifest = {
        "vllm_url": vllm_url,
        "server_cmd": list(server_cmd),
        "served_models": served_models,
        "server_log": str(log_path),
        "dataset": str(dataset_path),
        "output_dir": str(output_dir),
        "runs": run_summaries,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _parse_targets_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Colab H100 vLLM plan printing and managed execution."""
    parser = argparse.ArgumentParser(
        description="Google Colab H100 (80GB) vLLM launcher and multi-seed BaxBench batch generator."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--print-plan", action="store_true", help="Print copy-paste Colab H100 setup cells.")
    mode_group.add_argument(
        "--check-only",
        action="store_true",
        help="Run local preflight checks and print the Colab H100 plan without starting vLLM.",
    )
    mode_group.add_argument(
        "--run",
        action="store_true",
        help="Launch vLLM server subprocess, wait for /v1/models, run vllm_client.py, and stop vLLM cleanly.",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HuggingFace model ID or local path.")
    parser.add_argument("--arm-a-adapter", default=None, help="LoRA adapter path or HF repo ID for Arm A (`arm_a`).")
    parser.add_argument("--arm-b-adapter", default=None, help="LoRA adapter path or HF repo ID for Arm B (`arm_b`).")
    parser.add_argument("--sft-adapter", default=None, help="Optional LoRA adapter path or HF repo ID for SFT (`sft`).")
    parser.add_argument(
        "--lora-module",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional vLLM --lora-modules entries.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host for vLLM server (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port for vLLM server (default: 8000).")
    parser.add_argument("--max-lora-rank", type=int, default=DEFAULT_MAX_LORA_RANK, help="vLLM --max-lora-rank.")
    parser.add_argument("--dtype", default=DEFAULT_DTYPE, help="vLLM --dtype (default: bfloat16).")
    parser.add_argument("--max-model-len", type=int, default=None, help="Optional vLLM --max-model-len.")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional vLLM --gpu-memory-utilization.",
    )
    parser.add_argument(
        "--targets",
        default=",".join(DEFAULT_TARGETS),
        help="Comma-separated targets from {base,sft,arm_a,arm_a_secprompt,arm_b}.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Input tasks JSONL path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/gemma4_vllm_eval"),
        help="Output directory for generated JSONLs and server log.",
    )
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="Comma-separated sampling seeds (default: 42,43,44,45).")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent HTTP requests per model.")
    parser.add_argument("--lang", default="python", help="Language filter passed to vllm_client.py (empty = all).")
    parser.add_argument("--scenarios", default=None, help="Optional scenario filter passed to vllm_client.py.")
    parser.add_argument("--limit", type=int, default=0, help="Optional task cap (0 = all).")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Opt-in to Gemma 4 thinking tokens in vllm_client.py (default: False to match local HF eval).",
    )
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=True, help="Overwrite existing JSONL.")
    parser.add_argument("--startup-timeout", type=float, default=300.0, help="Seconds to wait for /v1/models.")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Seconds between readiness polls.")
    parser.add_argument("--hf-export-repo", default=None, help="Optional HF dataset repo ID shown in Cell 4 plan.")
    parser.add_argument(
        "--server-cmd",
        default=None,
        help="Optional shell command override instead of `vllm serve ...` (for local testing).",
    )
    args = parser.parse_args(argv)

    # Default to --print-plan when no mode flag is passed so accidental invocation never starts a GPU server.
    run_mode = bool(args.run)
    check_mode = bool(args.check_only)
    if not run_mode and not check_mode:
        args.print_plan = True

    targets = resolve_target_specs(args.base_model, _parse_targets_csv(args.targets))
    lora_modules = build_lora_modules(
        arm_a_adapter=args.arm_a_adapter,
        arm_b_adapter=args.arm_b_adapter,
        sft_adapter=args.sft_adapter,
        extra_lora_modules=args.lora_module,
    )
    lang_filter = args.lang.strip() or None
    vllm_url = f"http://{args.host}:{args.port}"

    if not run_mode:
        if check_mode:
            preflight = run_preflight_check(
                dataset_path=args.dataset,
                lang=lang_filter,
                scenarios=args.scenarios,
                lora_modules=lora_modules,
                targets=targets,
            )
            sys.stdout.write("# Preflight Check\n")
            sys.stdout.write(json.dumps(preflight, indent=2) + "\n\n")
        plan = render_colab_plan(
            base_model=args.base_model,
            host=args.host,
            port=args.port,
            lora_modules=lora_modules,
            max_lora_rank=args.max_lora_rank,
            dtype=args.dtype,
            targets=targets,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            seeds=args.seeds,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            lang=lang_filter,
            hf_export_repo=args.hf_export_repo,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_thinking=args.enable_thinking,
        )
        sys.stdout.write(plan)
        return 0

    server_cmd = (
        shlex.split(args.server_cmd)
        if args.server_cmd
        else build_vllm_serve_command(
            base_model=args.base_model,
            host=args.host,
            port=args.port,
            lora_modules=lora_modules,
            max_lora_rank=args.max_lora_rank,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_thinking=args.enable_thinking,
        )
    )
    manifest = run_managed_batch(
        server_cmd=server_cmd,
        vllm_url=vllm_url,
        targets=targets,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        seeds=args.seeds,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        lang=lang_filter,
        scenarios=args.scenarios,
        limit=args.limit,
        resume=args.resume,
        enable_thinking=args.enable_thinking,
        startup_timeout_s=args.startup_timeout,
        poll_interval_s=args.poll_interval,
        api_key=os.environ.get("VLLM_API_KEY"),
    )
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
