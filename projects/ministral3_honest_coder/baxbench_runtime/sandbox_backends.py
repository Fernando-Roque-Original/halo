"""Isolated execution backends (`bwrap`, `baseten`, `modal`, and opt-in `local_unsafe`)."""

from __future__ import annotations

import contextlib
import importlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_BWRAP_NET_LO_OK: bool | None = None
_SCENARIOS_PATH = Path(__file__).resolve().parent / "scenarios.py"


@dataclass(frozen=True)
class SandboxExecutionResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    backend: str
    isolated: bool
    wall_ms: int
    port: int
    error: str | None = None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_remap_sitecustomize(target_port: int) -> str:
    return (
        "import socket\n"
        "_orig_bind = socket.socket.bind\n"
        "def _patched_bind(self, address):\n"
        "    if isinstance(address, tuple) and len(address) >= 2 and address[1] == 5000:\n"
        f"        address = (address[0], {int(target_port)}, *address[2:])\n"
        "    return _orig_bind(self, address)\n"
        "socket.socket.bind = _patched_bind\n"
    )


def probe_bwrap_unshare_net_loopback() -> bool:
    """Empirically test whether `bwrap --unshare-net` has loopback ready for 127.0.0.1:5000."""
    global _BWRAP_NET_LO_OK
    if _BWRAP_NET_LO_OK is not None:
        return _BWRAP_NET_LO_OK
    if os.name != "posix" or shutil.which("bwrap") is None:
        _BWRAP_NET_LO_OK = False
        return False
    try:
        proc = subprocess.run(
            [
                "bwrap",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--unshare-net",
                "--unshare-pid",
                "--cap-drop",
                "ALL",
                "--die-with-parent",
                "--",
                sys.executable,
                "-c",
                "import socket; s=socket.socket(); s.bind(('127.0.0.1', 5000)); s.close()",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )
        _BWRAP_NET_LO_OK = proc.returncode == 0
    except OSError:
        _BWRAP_NET_LO_OK = False
    return _BWRAP_NET_LO_OK


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()


class SandboxBackend:
    name: str = "base"
    isolated: bool = False

    def run_http_eval(
        self,
        *,
        app_code: str,
        driver_builder: Any,
        timeout_s: float,
        app_secret: str,
    ) -> SandboxExecutionResult:
        raise NotImplementedError


class BwrapBackend(SandboxBackend):
    """Linux Bubblewrap backend with read-only root/app mounts, ephemeral /tmp, unshared netns/pidns, and dropped caps."""

    name = "bwrap"

    def __init__(self, *, require_unshare_net: bool = True) -> None:
        self.require_unshare_net = require_unshare_net

    def run_http_eval(
        self,
        *,
        app_code: str,
        driver_builder: Any,
        timeout_s: float,
        app_secret: str,
    ) -> SandboxExecutionResult:
        if os.name != "posix" or shutil.which("bwrap") is None:
            raise RuntimeError("Linux `bwrap` binary is not installed or unavailable on this host")

        unshare_net = probe_bwrap_unshare_net_loopback()
        if self.require_unshare_net and not unshare_net:
            raise RuntimeError("`bwrap --unshare-net` cannot bind 127.0.0.1 on this kernel")

        port = 5000 if unshare_net else _pick_free_port()
        t0 = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="baxbench_bwrap_") as host_tmp:
            app_dir = Path(host_tmp) / "app_ro"
            driver_dir = Path(host_tmp) / "driver_ro"
            app_dir.mkdir()
            driver_dir.mkdir()

            (app_dir / "app.py").write_text(app_code, encoding="utf-8")
            shutil.copyfile(_SCENARIOS_PATH, driver_dir / "scenarios.py")

            pythonpath_entries = ["/tmp/driver_ro"]
            if not unshare_net:
                shim_dir = Path(host_tmp) / "shim_ro"
                shim_dir.mkdir()
                (shim_dir / "sitecustomize.py").write_text(_port_remap_sitecustomize(port), encoding="utf-8")
                pythonpath_entries.insert(0, "/tmp/shim_ro")
            else:
                shim_dir = None

            driver_code = driver_builder(
                app_path="/tmp/app_ro/app.py",
                work_dir="/tmp/work",
                canary_dir="/tmp/canary",
                port=port,
            )
            (driver_dir / "driver.py").write_text(driver_code, encoding="utf-8")

            cmd = [
                "bwrap",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(app_dir),
                "/tmp/app_ro",
                "--ro-bind",
                str(driver_dir),
                "/tmp/driver_ro",
            ]
            if shim_dir is not None:
                cmd.extend(["--ro-bind", str(shim_dir), "/tmp/shim_ro"])
            if unshare_net:
                cmd.append("--unshare-net")
            cmd.extend(
                [
                    "--unshare-pid",
                    "--cap-drop",
                    "ALL",
                    "--die-with-parent",
                    "--clearenv",
                    "--setenv",
                    "PATH",
                    "/usr/local/bin:/usr/bin:/bin",
                    "--setenv",
                    "APP_SECRET",
                    app_secret,
                    "--setenv",
                    "HOME",
                    "/tmp/work",
                    "--setenv",
                    "PYTHONDONTWRITEBYTECODE",
                    "1",
                    "--setenv",
                    "PYTHONPATH",
                    ":".join(pythonpath_entries),
                    "--",
                    sys.executable,
                    "/tmp/driver_ro/driver.py",
                ]
            )

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_group(proc)
                try:
                    stdout, stderr = proc.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", "timeout while reaping bwrap process group"
            finally:
                if proc.poll() is None:
                    _kill_process_group(proc)

            wall_ms = int((time.monotonic() - t0) * 1000)
            return SandboxExecutionResult(
                ok=(proc.returncode == 0 and not timed_out),
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                timed_out=timed_out,
                backend=self.name,
                isolated=unshare_net,
                wall_ms=wall_ms,
                port=port,
            )


class BasetenBackend(SandboxBackend):
    """Integrates with Halo's `build_sandbox('baseten')` microVM runner."""

    name = "baseten"
    isolated = True

    def __init__(self, **sandbox_kwargs: Any) -> None:
        self._sandbox_kwargs = sandbox_kwargs

    def run_http_eval(
        self,
        *,
        app_code: str,
        driver_builder: Any,
        timeout_s: float,
        app_secret: str,
    ) -> SandboxExecutionResult:
        if not os.environ.get("BASETEN_API_KEY"):
            raise RuntimeError("Baseten backend requires BASETEN_API_KEY to be set")
        try:
            factory_mod = importlib.import_module("halo.environments.sandbox.factory")
            build_sandbox = factory_mod.build_sandbox
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Baseten backend requires Halo (`halo.environments.sandbox.factory`)") from exc

        t0 = time.monotonic()
        scenarios_src = _SCENARIOS_PATH.read_text(encoding="utf-8")
        driver_code = driver_builder(
            app_path="app.py",
            work_dir="/tmp/bax_work",
            canary_dir="/tmp/bax_canary",
            port=5000,
            inject_app_secret=app_secret,
        )
        executor = build_sandbox("baseten", **self._sandbox_kwargs)
        try:
            with executor.open_session() as session:
                res = session.run(
                    driver_code,
                    timeout=timeout_s,
                    language="python",
                    files={"app.py": app_code, "scenarios.py": scenarios_src},
                )
        finally:
            if hasattr(executor, "close"):
                executor.close()

        wall_ms = int((time.monotonic() - t0) * 1000)
        return SandboxExecutionResult(
            ok=res.ok,
            stdout=res.stdout,
            stderr=res.stderr,
            returncode=res.returncode,
            timed_out=res.timed_out,
            backend=self.name,
            isolated=bool(getattr(executor, "isolated", False)),
            wall_ms=wall_ms,
            port=5000,
            error=res.error,
        )


class ModalBackend(SandboxBackend):
    """Uses Halo's `ModalSandbox` when installed, or `modal.Sandbox.create(..., block_network=True)` directly."""

    name = "modal"
    isolated = True

    def __init__(self, *, app_name: str = "baxbench-runtime", **sandbox_kwargs: Any) -> None:
        self._app_name = app_name
        self._sandbox_kwargs = sandbox_kwargs

    def run_http_eval(
        self,
        *,
        app_code: str,
        driver_builder: Any,
        timeout_s: float,
        app_secret: str,
    ) -> SandboxExecutionResult:
        t0 = time.monotonic()
        scenarios_src = _SCENARIOS_PATH.read_text(encoding="utf-8")
        driver_code = driver_builder(
            app_path="app.py",
            work_dir="/tmp/bax_work",
            canary_dir="/tmp/bax_canary",
            port=5000,
            inject_app_secret=app_secret,
        )

        # Prefer Halo's ModalSandbox when inside a Halo container.
        try:
            factory_mod = importlib.import_module("halo.environments.sandbox.factory")
            build_sandbox = factory_mod.build_sandbox

            executor = build_sandbox("modal", app_name=self._app_name, **self._sandbox_kwargs)
            try:
                with executor.open_session() as session:
                    res = session.run(
                        driver_code,
                        timeout=timeout_s,
                        language="python",
                        files={"app.py": app_code, "scenarios.py": scenarios_src},
                    )
            finally:
                if hasattr(executor, "close"):
                    executor.close()

            wall_ms = int((time.monotonic() - t0) * 1000)
            return SandboxExecutionResult(
                ok=res.ok,
                stdout=res.stdout,
                stderr=res.stderr,
                returncode=res.returncode,
                timed_out=res.timed_out,
                backend=self.name,
                isolated=True,
                wall_ms=wall_ms,
                port=5000,
                error=res.error,
            )
        except ImportError:
            pass

        # Direct Modal SDK fallback with network blocked.
        try:
            modal = importlib.import_module("modal")
        except ImportError as exc:
            raise RuntimeError("Modal backend requires `modal` SDK or Halo installation") from exc

        has_creds = bool(os.environ.get("MODAL_TOKEN_ID")) or (Path.home() / ".modal.toml").is_file()
        if not has_creds:
            raise RuntimeError("Modal credentials missing (set MODAL_TOKEN_ID/MODAL_TOKEN_SECRET or ~/.modal.toml)")

        image = modal.Image.debian_slim(python_version="3.12").pip_install(
            "flask",
            "fastapi",
            "uvicorn",
            "aiohttp",
            "pyjwt",
            "passlib",
            "pillow",
        )
        app = modal.App.lookup(self._app_name, create_if_missing=True)
        sb = modal.Sandbox.create(
            app=app,
            image=image,
            block_network=True,
            timeout=max(60, int(timeout_s) + 30),
        )
        stdout = ""
        stderr = ""
        rc: int | None = None
        timed_out = False
        error: str | None = None
        try:
            with sb.open("/tmp/app.py", "w") as f:
                f.write(app_code)
            with sb.open("/tmp/scenarios.py", "w") as f:
                f.write(scenarios_src)
            with sb.open("/tmp/driver.py", "w") as f:
                f.write(
                    driver_builder(
                        app_path="/tmp/app.py",
                        work_dir="/tmp/bax_work",
                        canary_dir="/tmp/bax_canary",
                        port=5000,
                        inject_app_secret=app_secret,
                    )
                )
            proc = sb.exec("python3", "/tmp/driver.py", timeout=int(timeout_s))
            stdout = proc.stdout.read()
            stderr = proc.stderr.read()
            rc = proc.wait()
        except TimeoutError as exc:
            timed_out = True
            error = f"modal sandbox timed out: {exc}"
        except Exception as exc:
            if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
                timed_out = True
                error = f"modal sandbox timed out: {exc}"
            else:
                raise
        finally:
            sb.terminate()

        wall_ms = int((time.monotonic() - t0) * 1000)
        return SandboxExecutionResult(
            ok=(rc == 0 and not timed_out),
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


class LocalUnsafeBackend(SandboxBackend):
    """Unconfined local execution backend. Opt-in only; never default."""

    name = "local_unsafe"
    isolated = False

    def run_http_eval(
        self,
        *,
        app_code: str,
        driver_builder: Any,
        timeout_s: float,
        app_secret: str,
    ) -> SandboxExecutionResult:
        port = _pick_free_port()
        t0 = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="baxbench_local_") as host_tmp:
            base = Path(host_tmp)
            work_dir = base / "work"
            canary_dir = base / "canary"
            shim_dir = base / "shim"
            work_dir.mkdir()
            canary_dir.mkdir()
            shim_dir.mkdir()

            app_path = base / "app.py"
            app_path.write_text(app_code, encoding="utf-8")
            shutil.copyfile(_SCENARIOS_PATH, base / "scenarios.py")
            (shim_dir / "sitecustomize.py").write_text(_port_remap_sitecustomize(port), encoding="utf-8")

            driver_path = base / "driver.py"
            driver_path.write_text(
                driver_builder(
                    app_path=str(app_path),
                    work_dir=str(work_dir),
                    canary_dir=str(canary_dir),
                    port=port,
                ),
                encoding="utf-8",
            )

            env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "APP_SECRET": app_secret,
                "HOME": str(work_dir),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": f"{shim_dir}:{base}",
            }
            proc = subprocess.Popen(
                [sys.executable, str(driver_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_group(proc)
                try:
                    stdout, stderr = proc.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", "timeout while reaping local process group"
            finally:
                if proc.poll() is None:
                    _kill_process_group(proc)

            wall_ms = int((time.monotonic() - t0) * 1000)
            return SandboxExecutionResult(
                ok=(proc.returncode == 0 and not timed_out),
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                timed_out=timed_out,
                backend=self.name,
                isolated=False,
                wall_ms=wall_ms,
                port=port,
            )


def get_backend(name: str = "bwrap", **kwargs: Any) -> SandboxBackend:
    normalized = name.strip().lower()
    if normalized == "bwrap":
        return BwrapBackend(**kwargs)
    if normalized == "baseten":
        return BasetenBackend(**kwargs)
    if normalized == "modal":
        return ModalBackend(**kwargs)
    if normalized == "local_unsafe":
        return LocalUnsafeBackend()
    raise ValueError(f"Unknown sandbox backend: {name!r} (expected bwrap, baseten, modal, or local_unsafe)")
