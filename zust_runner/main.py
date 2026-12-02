"""Execute a single training run inside a Runpod workspace."""

from __future__ import annotations

import codecs
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

from typing import Any

from zust_runner.http_client import create_runner_client, merge_runner_headers, with_transport_retries
from zust_runner.config_paths import normalize_config_rel
from zust_runner.metrics import run_training_with_metrics
from zust_runner.outbound import RunOutbound
from zust_runner.sync_coordinator import RunSyncCoordinator
from zust_runner.runner_cache import EFFECTIVE_CONFIG_FILE, EFFECTIVE_ENV_FILE, fetch_cached_bytes, outbound_dir

API_BASE = os.environ.get("ZUST_API_BASE", "").rstrip("/")
RUN_ID = os.environ.get("ZUST_RUN_ID", "")
RUN_TOKEN = os.environ.get("ZUST_RUN_TOKEN", "")
REPOSITORY = os.environ.get("ZUST_REPOSITORY", "")
COMMIT_SHA = os.environ.get("ZUST_COMMIT_SHA", "")
GIT_BRANCH = (os.environ.get("ZUST_GIT_BRANCH", "main") or "main").strip() or "main"
CONFIG_PATH = os.environ.get("ZUST_CONFIG_PATH", "")
RUN_TEST_INFERENCE = os.environ.get("ZUST_RUN_TEST_INFERENCE", "0") == "1"
SETUP_ARGV = json.loads(os.environ.get("ZUST_SETUP_ARGV", "[]"))
TRAINING_ARGV = json.loads(os.environ.get("ZUST_TRAINING_ARGV", "[]"))
INFERENCE_ARGV = json.loads(os.environ.get("ZUST_INFERENCE_ARGV", "[]"))

_LOG_LOCK = threading.Lock()
_coordinator: RunSyncCoordinator | None = None
RESTART_EXIT_CODE = 143
PURGE_EXIT_CODE = 144


def _inference_plan() -> tuple[bool, list[str]]:
    """Read after-training inference from the live session, falling back to startup env."""
    enabled = RUN_TEST_INFERENCE
    argv = list(INFERENCE_ARGV)
    if not API_BASE or not RUN_ID or not RUN_TOKEN:
        return enabled, argv
    try:
        from zust_runner.runner_cache import fetch_session_once

        with create_runner_client() as client:
            poll = fetch_session_once(
                client,
                api_base=API_BASE,
                run_id=RUN_ID,
                headers=merge_runner_headers({"Authorization": f"Bearer {RUN_TOKEN}"}),
            )
    except Exception:
        return enabled, argv
    if not poll.live or not isinstance(poll.body, dict) or "run_test_inference" not in poll.body:
        return enabled, argv
    raw_argv = poll.body.get("inference_argv") or []
    if not isinstance(raw_argv, list):
        raw_argv = []
    return bool(poll.body.get("run_test_inference")), [str(part) for part in raw_argv if str(part)]


def _runner_generation() -> int:
    return int(os.environ.get("ZUST_RUNNER_GENERATION", "1") or "1")


def _warm_restart() -> bool:
    return os.environ.get("ZUST_WARM_RESTART", "").strip() == "1"


def _skip_setup() -> bool:
    return os.environ.get("ZUST_SKIP_SETUP", "").strip() == "1"


def _repo_has_pyproject(checkout: Path) -> bool:
    return (checkout / "pyproject.toml").is_file()


def _is_python_invocation(argv: list[str]) -> bool:
    if not argv:
        return False
    first = Path(argv[0]).name
    if first in ("python", "python3") or first.startswith("python3."):
        return True
    if argv[0] == sys.executable:
        return True
    return first.endswith(".py")


def normalize_uv_argv(argv: list[str], *, checkout: Path) -> list[str]:
    """Run repo commands through uv when the project ships a pyproject.toml."""
    if not argv or not _repo_has_pyproject(checkout):
        return argv
    if Path(argv[0]).name == "uv":
        return argv
    if _is_python_invocation(argv):
        if Path(argv[0]).suffix == ".py":
            return ["uv", "run", "python", *argv]
        return ["uv", "run", *argv]
    return argv


def effective_setup_argv(checkout: Path) -> list[str]:
    if SETUP_ARGV:
        return list(SETUP_ARGV)
    if _skip_setup() or not _repo_has_pyproject(checkout):
        return []
    return ["uv", "sync"]


def _control_exit(control: int) -> int | None:
    if control == 2:
        return RESTART_EXIT_CODE
    if control == 3:
        return PURGE_EXIT_CODE
    if control:
        return 130
    return None


def _stopped_for_control(code: int) -> bool:
    return code in (RESTART_EXIT_CODE, PURGE_EXIT_CODE)


_GITHUB_TOKEN_IN_URL = re.compile(r"x-access-token:[^@\s]+", re.IGNORECASE)


def scrub_github_credentials(line: str) -> str:
    return _GITHUB_TOKEN_IN_URL.sub("x-access-token:redacted", line)


def _emit_log(outbound: RunOutbound, stream: str, line: str) -> None:
    line = scrub_github_credentials(line)
    if _coordinator is not None:
        _coordinator.buffer_log(stream, line)
        return
    outbound.append_log(stream, line)


def _handle_control(outbound: RunOutbound, **fields: Any) -> int | None:
    if _coordinator is not None:
        control = _coordinator.sync_now(progress=fields or None, heartbeat=True)
    else:
        control = outbound.post_progress(**fields)
    exit_code = _control_exit(control)
    if exit_code is None:
        return None
    if exit_code == 130:
        if outbound._last_run_cancelled:
            outbound.post_progress(
                execution_status="CANCELLED",
                phase="finished",
                failed_stage="cancelled",
            )
        else:
            outbound.post_progress(
                execution_status="FAILED",
                phase="finished",
                failed_stage="stopped",
                cancel_requested=False,
            )
    return exit_code


def resolve_workspace_root() -> Path:
    """Run directory. Local launches set ZUST_WORKSPACE_ROOT; Runpod uses /workspace/runs/<id>."""
    override = os.environ.get("ZUST_WORKSPACE_ROOT", "").strip()
    if override:
        return Path(override)
    return Path("/workspace/runs") / os.environ.get("ZUST_RUN_ID", "")


def _headers() -> dict[str, str]:
    return merge_runner_headers({"Authorization": f"Bearer {RUN_TOKEN}"})


class StreamSplitter:
    """Turn a process byte stream into log records.

    A newline ends a record. A carriage return, which is how progress bars
    redraw the current row, is its own record prefixed with ``\\r`` so the
    viewer can overwrite that row instead of appending another line.
    """

    def __init__(self) -> None:
        self.buf = ""
        self.overwrite = False
        self.published = True
        self.held_cr = False
        self.last_cr: str | None = None

    def feed(self, data: str) -> list[str]:
        out: list[str] = []
        if self.held_cr:
            self.held_cr = False
            if data.startswith("\n"):
                out.extend(self._newline())
                data = data[1:]
            else:
                self._enter_cr(out)
        if data.endswith("\r") and not data.endswith("\r\n"):
            self.held_cr = True
            data = data[:-1]
        self._consume(data, out)
        if self.held_cr:
            return out
        if self.overwrite and self.buf and not self.published:
            self._publish_cr(out)
        return out

    def finish(self) -> list[str]:
        out: list[str] = []
        if self.held_cr:
            self.held_cr = False
            self._enter_cr(out)
        if self.buf and not self.published:
            if self.overwrite:
                self._publish_cr(out)
            else:
                out.append(self.buf)
                self.buf = ""
                self.published = True
        return out

    def _consume(self, data: str, out: list[str]) -> None:
        index = 0
        while index < len(data):
            char = data[index]
            if char == "\r" and index + 1 < len(data) and data[index + 1] == "\n":
                out.extend(self._newline())
                index += 2
                continue
            if char == "\r":
                self._enter_cr(out)
                index += 1
                continue
            if char == "\n":
                out.extend(self._newline())
                index += 1
                continue
            self.buf += char
            self.published = False
            index += 1

    def _enter_cr(self, out: list[str]) -> None:
        if self.buf and not self.published:
            if self.overwrite:
                self._publish_cr(out)
            else:
                out.append(self.buf)
                self.last_cr = None
        self.overwrite = True
        self.buf = ""
        self.published = True

    def _newline(self) -> list[str]:
        out: list[str] = []
        if self.overwrite:
            if self.buf and not self.published:
                self._publish_cr(out)
            out.append("\n")
        else:
            out.append(self.buf)
        self.buf = ""
        self.overwrite = False
        self.published = True
        self.last_cr = None
        return out

    def _publish_cr(self, out: list[str]) -> None:
        self.published = True
        if not self.buf.strip():
            return
        record = "\r" + self.buf
        if record == self.last_cr:
            return
        self.last_cr = record
        out.append(record)


def _drain(outbound: RunOutbound, stream: str, pipe) -> None:
    splitter = StreamSplitter()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        chunk = pipe.read(4096)
        if not chunk:
            break
        for record in splitter.feed(decoder.decode(chunk)):
            with _LOG_LOCK:
                _emit_log(outbound, stream, record)
    for record in splitter.feed(decoder.decode(b"", final=True)):
        with _LOG_LOCK:
            _emit_log(outbound, stream, record)
    for record in splitter.finish():
        with _LOG_LOCK:
            _emit_log(outbound, stream, record)


def _use_image_torch() -> bool:
    return os.environ.get("ZUST_USE_IMAGE_TORCH", "").strip() == "1"


def _venv_includes_system_site_packages(cwd: Path) -> bool:
    config = cwd / ".venv" / "pyvenv.cfg"
    if not config.is_file():
        return False
    for line in config.read_text().splitlines():
        if line.strip() == "include-system-site-packages = true":
            return True
    return False


def _with_uv_flag(argv: list[str], flag: str, value: str | None = None) -> list[str]:
    if value is None:
        if flag in argv:
            return argv
        return [*argv[:2], flag, *argv[2:]]
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv) and argv[index + 1] == value:
            return argv
        if token == f"{flag}={value}":
            return argv
    return [*argv[:2], flag, value, *argv[2:]]


# PyPI torch wheels pull these in; Runpod PyTorch images already ship CUDA libs on the system interpreter.
_IMAGE_TORCH_SKIP_PACKAGES = (
    "torch",
    "triton",
    "nvidia-cublas-cu12",
    "nvidia-cuda-cupti-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-cusparselt-cu12",
    "nvidia-nccl-cu12",
    "nvidia-nvjitlink-cu12",
    "nvidia-nvtx-cu12",
)


def _with_uv_skip_image_torch_packages(argv: list[str]) -> list[str]:
    result = argv
    for package in _IMAGE_TORCH_SKIP_PACKAGES:
        result = _with_uv_flag(result, "--no-install-package", package)
    return result


def _image_torch_steps(argv: list[str], cwd: Path) -> tuple[list[list[str]], list[str]]:
    """Keep the image's PyTorch instead of downloading the PyPI wheel into .venv.

    uv sync installs torch, and the CUDA nvidia wheels it depends on, into an
    isolated virtualenv. uv run syncs again before the command. On a Runpod
    PyTorch image those packages are already on the system interpreter.
    """
    if not _use_image_torch() or len(argv) < 2 or Path(argv[0]).name != "uv":
        return [], argv
    if argv[1] not in {"sync", "run"}:
        return [], argv
    prelude: list[list[str]] = []
    if not _venv_includes_system_site_packages(cwd):
        prelude.append(
            ["uv", "venv", "--python", sys.executable, "--system-site-packages", ".venv"]
        )
    if argv[1] == "run":
        prelude.append(_with_uv_skip_image_torch_packages(["uv", "sync"]))
        return prelude, _with_uv_flag(argv, "--no-sync")
    return prelude, _with_uv_skip_image_torch_packages(argv)


def _stop_process_group(process: subprocess.Popen[bytes]) -> None:
    """Stop the command and every child it started. A plain terminate leaves workers behind."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            process.kill()
        process.wait()


def _run_argv(outbound: RunOutbound, argv: list[str], cwd: Path) -> int:
    if not argv:
        return 0
    prelude, argv = _image_torch_steps(argv, cwd)
    for step in prelude:
        code = _run_argv(outbound, step, cwd)
        if code != 0:
            return code
    env = None
    if _use_image_torch():
        env = os.environ.copy()
        env["UV_PYTHON_PREFERENCE"] = "only-system"
    process = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        shell=False,
        start_new_session=True,
    )
    assert process.stdout is not None
    assert process.stderr is not None
    stdout_thread = threading.Thread(target=_drain, args=(outbound, "stdout", process.stdout), daemon=True)
    stderr_thread = threading.Thread(target=_drain, args=(outbound, "stderr", process.stderr), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    while process.poll() is None:
        control = outbound.consume_control()
        if control == 0 and _coordinator is None:
            control = outbound.post_progress()
            time.sleep(1.0)
        elif control == 0:
            time.sleep(0.5)
        exit_code = _control_exit(control)
        if exit_code is not None:
            _stop_process_group(process)
            stdout_thread.join(timeout=2)
            stderr_thread.join(timeout=2)
            return exit_code
    code = process.returncode if process.returncode is not None else process.wait()
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)
    return code


def _root_path() -> str:
    path = os.environ.get("ZUST_ROOT_PATH", ".").strip().replace("\\", "/")
    if path in ("", ".", "./"):
        return "."
    path = path.strip("/")
    parts = [part for part in path.split("/") if part != "."]
    if not parts or any(part in ("", "..") for part in parts):
        raise ValueError("Root folder escapes repository")
    return "/".join(parts)


def _training_workdir(checkout: Path) -> Path:
    """Directory inside the clone where config and training commands run."""
    root = _root_path()
    if root == ".":
        return checkout
    destination = _validate_repo_relative_path(checkout, root)
    if not destination.is_dir():
        raise ValueError(f"Root folder not found in repository: {root}")
    return destination


def _validate_repo_relative_path(checkout: Path, config_path: str) -> Path:
    normalized = config_path.replace("\\", "/").lstrip("/")
    if ".." in normalized.split("/"):
        raise ValueError("Config path escapes repository root")
    destination = (checkout / normalized).resolve()
    checkout_resolved = checkout.resolve()
    if destination != checkout_resolved and checkout_resolved not in destination.parents:
        raise ValueError("Config path escapes repository root")
    return destination


def _write_bytes_atomic(destination: Path, content: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=destination.parent) as handle:
        handle.write(content)
        temp_name = handle.name
    os.replace(temp_name, destination)


def _write_config_bytes(checkout: Path, config_path: str, content: bytes) -> None:
    destination = _validate_repo_relative_path(checkout, config_path)
    _write_bytes_atomic(destination, content)


def _write_repo_dotenv(checkout: Path, content: bytes) -> None:
    if not content.strip():
        return
    _write_bytes_atomic(checkout / ".env", content)


def _public_github_remote(owner: str, repo: str) -> str:
    return f"https://github.com/{owner}/{repo}.git"


def _github_remote_url(owner: str, repo: str) -> str:
    token = os.environ.get("ZUST_GITHUB_TOKEN", "").strip()
    if token:
        return f"https://x-access-token:{token}@github.com/{owner}/{repo}.git"
    return _public_github_remote(owner, repo)


def _clear_origin_credentials(checkout: Path, outbound: RunOutbound, owner: str, repo: str) -> None:
    if not (checkout / ".git").is_dir():
        return
    _run_argv(
        outbound,
        ["git", "remote", "set-url", "origin", _public_github_remote(owner, repo)],
        checkout,
    )


def _maybe_clean_tensorboard(
    outbound: RunOutbound,
    project_root: Path,
    *,
    repo_root: Path,
) -> None:
    if os.environ.get("ZUST_CLEAN_TENSORBOARD") != "1":
        return
    from zust_runner.tensorboard_clean import clean_tensorboard_events

    config_rel = normalize_config_rel(CONFIG_PATH, _root_path())
    acked = None
    if _coordinator is not None:
        _coordinator.bind_project_dir(project_root, repo_root=repo_root)
        _coordinator.flush_metrics_barrier()
        acked = _coordinator.cursor
    removed = clean_tensorboard_events(
        project_root,
        config_rel,
        repo_root=repo_root,
        acked=acked,
    )
    _emit_log(
        outbound,
        "stdout",
        f"Cleared {removed} TensorBoard event file(s) before training restart.",
    )
    outbound.post_progress(runner_clean_tensorboard=False)


def _clone_commit(checkout: Path, outbound: RunOutbound) -> None:
    owner, repo = REPOSITORY.split("/", 1)
    if _warm_restart() and (checkout / ".git").is_dir():
        _clear_origin_credentials(checkout, outbound, owner, repo)
        return
    remote = _github_remote_url(owner, repo)
    checkout.mkdir(parents=True, exist_ok=True)
    _run_argv(outbound, ["git", "init", "-b", GIT_BRANCH], checkout)
    _run_argv(outbound, ["git", "remote", "add", "origin", remote], checkout)
    _run_argv(outbound, ["git", "fetch", "--depth", "1", "origin", COMMIT_SHA], checkout)
    _run_argv(outbound, ["git", "checkout", "--detach", "FETCH_HEAD"], checkout)
    _clear_origin_credentials(checkout, outbound, owner, repo)


def run() -> int:
    if not (API_BASE and RUN_ID and RUN_TOKEN and REPOSITORY and COMMIT_SHA and CONFIG_PATH):
        print("Missing required runner environment", file=sys.stderr)
        return 2

    checkout = resolve_workspace_root() / "repo"
    cache_dir = resolve_workspace_root() / "outbound"
    try:
        with create_runner_client() as client:
            outbound = RunOutbound(
                client,
                api_base=API_BASE,
                run_id=RUN_ID,
                headers=_headers(),
                cache_dir=cache_dir,
                runner_generation=_runner_generation(),
            )
            global _coordinator
            from zust_runner.workspace_snapshot import workspace_snapshot_payload

            config_rel = normalize_config_rel(CONFIG_PATH, _root_path())
            _coordinator = RunSyncCoordinator(
                outbound,
                cache_dir=cache_dir,
                checkout=checkout,
                repo_root=checkout,
                config_rel=config_rel,
                workspace_payload=workspace_snapshot_payload,
            )
            _coordinator.start()
            try:
                return _execute(client, outbound, checkout)
            finally:
                _coordinator.stop()
                _coordinator = None
                outbound.flush()
    except Exception as exc:
        print(f"Runner failed: {exc}", file=sys.stderr)
        try:
            with create_runner_client() as client:
                failed_outbound = RunOutbound(
                    client,
                    api_base=API_BASE,
                    run_id=RUN_ID,
                    headers=_headers(),
                    cache_dir=cache_dir,
                    runner_generation=_runner_generation(),
                )
                failed_outbound.post_progress(
                    execution_status="FAILED",
                    phase="finished",
                    failed_stage="runner",
                )
                failed_outbound.flush()
        except Exception:
            pass
        return 1


def _execute(client: httpx.Client, outbound: RunOutbound, checkout: Path) -> int:
    failed_stage: str | None = None
    setup_code: int | None = None
    training_code: int | None = None
    inference_code: int | None = None
    execution_status = "FAILED"

    interrupted = _handle_control(outbound, phase="cloning", execution_status="RUNNING")
    if interrupted is not None:
        return interrupted

    _clone_commit(checkout, outbound)
    workdir = _training_workdir(checkout)
    _maybe_clean_tensorboard(outbound, workdir, repo_root=checkout)
    if _coordinator is not None:
        _coordinator.sync_now(heartbeat=True, include_workspace=True)

    setup_argv = effective_setup_argv(workdir)
    if setup_argv and not _skip_setup():
        interrupted = _handle_control(outbound, phase="setup")
        if interrupted is not None:
            return interrupted
        setup_code = _run_argv(outbound, setup_argv, workdir)
        if _stopped_for_control(setup_code):
            return setup_code
        if setup_code != 0:
            failed_stage = "setup"
            outbound.post_progress(
                execution_status="FAILED",
                phase="finished",
                failed_stage=failed_stage,
                setup_exit_code=setup_code,
            )
            return setup_code

    interrupted = _handle_control(outbound, phase="writing_config")
    if interrupted is not None:
        return interrupted

    cache_root = outbound_dir()
    config_bytes = fetch_cached_bytes(
        client,
        url=f"{API_BASE}/api/v1/internal/runs/{RUN_ID}/effective-config",
        headers=_headers(),
        cache_path=cache_root / EFFECTIVE_CONFIG_FILE,
    )
    env_bytes = fetch_cached_bytes(
        client,
        url=f"{API_BASE}/api/v1/internal/runs/{RUN_ID}/effective-env",
        headers=_headers(),
        cache_path=cache_root / EFFECTIVE_ENV_FILE,
    )
    config_rel = normalize_config_rel(CONFIG_PATH, _root_path())
    _write_config_bytes(workdir, config_rel, config_bytes)
    _write_repo_dotenv(workdir, env_bytes)
    if _coordinator is not None:
        _coordinator.bind_project_dir(workdir, repo_root=checkout)
        from zust_runner.metrics import resolve_training_log_dir

        metrics_dir = resolve_training_log_dir(workdir, config_rel, repo_root=checkout)
        if metrics_dir is not None:
            _emit_log(outbound, "stdout", f"TensorBoard metrics: {metrics_dir}")
        else:
            _emit_log(
                outbound,
                "stdout",
                "TensorBoard metrics disabled (config missing or train.log_dir empty)",
            )

    interrupted = _handle_control(outbound, phase="training")
    if interrupted is not None:
        return interrupted
    if workdir != checkout:
        _emit_log(outbound, "stdout", f"Working directory: {_root_path()}")
    training_argv = normalize_uv_argv(TRAINING_ARGV, checkout=workdir)
    training_code = run_training_with_metrics(
        client,
        training_argv,
        workdir,
        config_rel,
        run_argv=lambda _client, argv, cwd: _run_argv(outbound, argv, cwd),
        coordinator=_coordinator,
    )
    if _stopped_for_control(training_code):
        return training_code
    if _coordinator is not None and not _coordinator.flush_metrics_barrier():
        _emit_log(
            outbound,
            "stderr",
            "TensorBoard metrics were still uploading when training finished.",
        )
    if training_code == 130:
        if outbound._last_run_cancelled:
            outbound.post_progress(
                execution_status="CANCELLED",
                phase="finished",
                failed_stage="cancelled",
                setup_exit_code=setup_code,
                training_exit_code=training_code,
            )
        else:
            outbound.post_progress(
                execution_status="FAILED",
                phase="finished",
                failed_stage="stopped",
                setup_exit_code=setup_code,
                training_exit_code=training_code,
                cancel_requested=False,
            )
        return training_code
    if training_code != 0:
        failed_stage = "training"
        outbound.post_progress(
            execution_status="FAILED",
            phase="finished",
            failed_stage=failed_stage,
            setup_exit_code=setup_code,
            training_exit_code=training_code,
        )
        return training_code

    execution_status = "COMPLETED"
    run_test_inference, inference_argv_live = _inference_plan()
    if run_test_inference and inference_argv_live:
        interrupted = _handle_control(outbound, phase="inference")
        if interrupted is not None:
            return interrupted
        inference_argv = normalize_uv_argv(inference_argv_live, checkout=workdir)
        inference_code = _run_argv(outbound, inference_argv, workdir)
        if _stopped_for_control(inference_code):
            return inference_code
        if inference_code != 0:
            failed_stage = "inference"
            execution_status = "FAILED"
            outbound.post_progress(
                execution_status=execution_status,
                phase="finished",
                failed_stage=failed_stage,
                setup_exit_code=setup_code,
                training_exit_code=training_code,
                inference_exit_code=inference_code,
            )
            return inference_code

    outbound.post_progress(
        execution_status=execution_status,
        phase="finished",
        setup_exit_code=setup_code,
        training_exit_code=training_code,
        inference_exit_code=inference_code,
    )
    return 0
