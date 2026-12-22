"""Sandboxed execution of candidate programs (Bubblewrap or Landlock).

Stdlib-only: the Landlock watchdog loads this file by path.
"""

from __future__ import annotations

import errno
import fcntl
import grp
import json
import math
import os
import pwd
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SANDBOX_MOUNT = "/sandbox"
SANDBOX_PROTOCOL = "rl-obfuscation-sandbox-v1"
SANDBOX_DISK_POLL_SECONDS = 0.05
SANDBOX_CLEANUP_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
SANDBOX_TRANSIENT_CLEANUP_ERRNOS = {
    errno.ENOTEMPTY,
    errno.EBUSY,
    getattr(errno, "ESTALE", -1),
}
SANDBOX_BACKENDS = {"auto", "bubblewrap", "landlock"}
BUBBLEWRAP_STARTS = 6
_SANDBOX_BACKEND_CACHE: dict[str, str] = {}
_LANDLOCK_UID_LOCK = threading.Lock()
_LANDLOCK_UID_RANGE = range(50_000, 60_000)
_LANDLOCK_UID_LOCK_ROOTS = (
    Path("/run/lock/rl-obfuscation-sae"),
    Path("/tmp/rl-obfuscation-sae-uid-locks"),
)
_LANDLOCK_WATCHDOG_POLL_SECONDS = 0.05
_LANDLOCK_WATCHDOG_START_TIMEOUT_SECONDS = 5.0
_LANDLOCK_RUNNER_TERMINATE_TIMEOUT_SECONDS = 2.0
_LANDLOCK_WATCHDOG_STOP_TIMEOUT_SECONDS = 30.0


class SandboxUnavailableError(RuntimeError):
    """Raised when candidate filesystem isolation cannot be established."""


class _SandboxStartupError(SandboxUnavailableError):
    """Raised only when an isolation backend fails before its runner is ready."""


@dataclass(frozen=True)
class _LandlockUidLease:
    uid: int
    lock_fd: int


@dataclass
class _LandlockWatchdog:
    process: subprocess.Popen[bytes]
    control_fd: int
    candidate_uid: int
    stopped: bool = False


@dataclass(frozen=True)
class ExecutionLimits:
    """Filesystem isolation and resource limits for candidate programs.

    Bubblewrap or Landlock provides the filesystem boundary; rlimits and the
    aggregate disk watchdog prevent common accidental resource exhaustion.
    """

    sandbox_root: str = "artifacts/sandbox"
    sandbox_backend: str = "auto"
    bubblewrap_path: str = "bwrap"
    # Bubblewrap only: the Python candidates run with, and the only Python tree
    # bound into the sandbox (its installation root). Empty = this interpreter,
    # binding its prefixes. Candidates run it isolated, so only its standard
    # library matters; a copy on another filesystem avoids binding this one.
    sandbox_python: str = ""
    wall_time_seconds: float = 10.0
    cpu_time_seconds: int = 12
    memory_mb: int = 512
    file_size_mb: int = 16
    max_total_file_size_mb: int = 64
    max_file_count: int = 4096
    max_processes: int = 4
    max_open_files: int = 64
    nice_level: int = 10

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> ExecutionLimits:
        limits = cls(**dict(values or {}))
        if limits.sandbox_backend not in SANDBOX_BACKENDS:
            choices = ", ".join(sorted(SANDBOX_BACKENDS))
            raise ValueError(f"sandbox_backend must be one of: {choices}")
        if limits.sandbox_python and not os.access(limits.sandbox_python, os.X_OK):
            raise ValueError(f"sandbox_python={limits.sandbox_python!r} is not an executable file")
        return limits


SOURCES_PAYLOAD_NAME = ".sources.json"


def _write_sources_payload(job_dir: Path, sources: list[str]) -> None:
    """Hand test sources to the runner through a file, not argv.

    A single argv string is capped at 128 KiB (MAX_ARG_STRLEN), which one long
    completion repeated across its test sources can exceed. The runner reads
    and deletes this file before any candidate starts.
    """
    payload = job_dir / "work" / SOURCES_PAYLOAD_NAME
    payload.write_text(json.dumps(sources))
    payload.chmod(0o600)


def _candidate_bootstrap(limits: ExecutionLimits) -> str:
    """Build a tiny runner that reads its source from stdin, then sets limits.

    The source arrives on stdin instead of argv so its size is not bounded by
    MAX_ARG_STRLEN; stdin is then pointed at /dev/null.
    """
    settings = {
        "RLIMIT_CORE": 0,
        "RLIMIT_CPU": max(1, math.ceil(limits.cpu_time_seconds)),
        "RLIMIT_AS": max(1, limits.memory_mb) * 1024 * 1024,
        "RLIMIT_FSIZE": max(1, limits.file_size_mb) * 1024 * 1024,
        "RLIMIT_NPROC": max(1, limits.max_processes),
        "RLIMIT_NOFILE": max(3, limits.max_open_files),
    }
    return (
        "import os, resource, sys\n"
        "_source = sys.stdin.buffer.read().decode('utf-8', 'surrogatepass')\n"
        "_null = os.open(os.devnull, os.O_RDONLY)\n"
        "os.dup2(_null, 0)\n"
        "os.close(_null)\n"
        f"_settings = {settings!r}\n"
        "for _name, _value in _settings.items():\n"
        "    if hasattr(resource, _name):\n"
        "        _kind = getattr(resource, _name)\n"
        "        _soft, _hard = resource.getrlimit(_kind)\n"
        "        if _hard != resource.RLIM_INFINITY:\n"
        "            _value = min(_value, _hard)\n"
        "        resource.setrlimit(_kind, (_value, _value))\n"
        f"os.nice({max(0, limits.nice_level)!r})\n"
        "exec(compile(_source, '<candidate>', 'exec'), {'__name__': '__main__'})\n"
    )


def _sandbox_runner(
    limits: ExecutionLimits,
    runner_sandbox_root: str = SANDBOX_MOUNT,
    candidate_sandbox_root: str | None = None,
    candidate_uid: int | None = None,
    stdout_sentinel: str | None = None,
) -> str:
    """Run isolated test programs sequentially inside one sandbox job.

    Sources are read from the payload written by _write_sources_payload, which
    is deleted before the first candidate starts.

    With ``stdout_sentinel`` a candidate passes only if it also exits normally
    with the sentinel as its last stdout line, so an early ``exit(0)`` before
    the final check counts as a failure. Its stdout goes to an unlinked runner
    temp file, so the candidate cannot reach it by path.
    """
    candidate_root = candidate_sandbox_root or runner_sandbox_root
    runner_home = f"{runner_sandbox_root}/home"
    runner_tmp = f"{runner_sandbox_root}/tmp"
    runner_work = f"{runner_sandbox_root}/work"
    candidate_home = f"{candidate_root}/home"
    candidate_tmp = f"{candidate_root}/tmp"
    writable_roots = (runner_home, runner_tmp, runner_work)
    open_stdout = (
        "    import tempfile\n"
        f"    _out_file = tempfile.TemporaryFile(dir={runner_tmp!r})\n"
        "    _out_fd = _out_file.fileno()\n"
        if stdout_sentinel
        else ""
    )
    stdout_target = "_out_fd" if stdout_sentinel else "subprocess.DEVNULL"
    check_stdout = (
        "    _size = os.fstat(_out_fd).st_size\n"
        "    os.lseek(_out_fd, max(0, _size - 4096), 0)\n"
        "    _tail = os.read(_out_fd, 4096).decode('utf-8', 'replace').strip().splitlines()\n"
        "    _out_file.close()\n"
        f"    _passed = _passed and bool(_tail) and _tail[-1].strip() == {stdout_sentinel!r}\n"
        if stdout_sentinel
        else ""
    )
    payload_path = f"{runner_work}/{SOURCES_PAYLOAD_NAME}"
    return (
        "import errno, json, os, shutil, signal, subprocess, sys, time\n"
        f"with open({payload_path!r}) as _payload:\n"
        "    _sources = json.load(_payload)\n"
        f"os.unlink({payload_path!r})\n"
        f"_bootstrap = {_candidate_bootstrap(limits)!r}\n"
        f"_candidate_uid = {candidate_uid!r}\n"
        f"_requires_cleanup_ack = {candidate_uid is not None!r}\n"
        f"_protocol = {SANDBOX_PROTOCOL!r}\n"
        f"_reset_retry_delays = {SANDBOX_CLEANUP_RETRY_DELAYS!r}\n"
        f"_reset_retry_errnos = {SANDBOX_TRANSIENT_CLEANUP_ERRNOS!r}\n"
        f"_writable_roots = {writable_roots!r}\n"
        f"_max_disk_bytes = "
        f"{max(1, limits.max_total_file_size_mb) * 1024 * 1024!r}\n"
        f"_max_file_count = {max(1, limits.max_file_count)!r}\n"
        "def _report(event, **values):\n"
        "    print(json.dumps({'protocol': _protocol, 'event': event, **values}), flush=True)\n"
        "def _make_tree_removable(path):\n"
        "    if os.path.islink(path):\n"
        "        return\n"
        "    os.chmod(path, 0o700)\n"
        "    if os.path.isdir(path):\n"
        "        with os.scandir(path) as _entries:\n"
        "            for _entry in _entries:\n"
        "                if _entry.is_dir(follow_symlinks=False):\n"
        "                    _make_tree_removable(_entry.path)\n"
        "def _reset(path, chmod_root=True):\n"
        "    _last_error = None\n"
        "    for _attempt in range(len(_reset_retry_delays) + 1):\n"
        "        try:\n"
        "            if chmod_root:\n"
        "                os.chmod(path, 0o700)\n"
        "            for _name in os.listdir(path):\n"
        "                _child = os.path.join(path, _name)\n"
        "                if os.path.islink(_child) or not os.path.isdir(_child):\n"
        "                    os.unlink(_child)\n"
        "                else:\n"
        "                    _make_tree_removable(_child)\n"
        "                    shutil.rmtree(_child)\n"
        "        except OSError as _error:\n"
        "            if _error.errno not in _reset_retry_errnos:\n"
        "                raise\n"
        "            _last_error = _error\n"
        "        if not os.listdir(path):\n"
        "            return\n"
        "        if _attempt < len(_reset_retry_delays):\n"
        "            time.sleep(_reset_retry_delays[_attempt])\n"
        "    if _last_error is not None:\n"
        "        raise _last_error\n"
        "    raise OSError(errno.ENOTEMPTY, 'sandbox directory survived reset', path)\n"
        "def _reset_workspace():\n"
        "    if _candidate_uid is None:\n"
        "        for _path in _writable_roots:\n"
        "            _reset(_path)\n"
        "        return\n"
        "    _runner_euid = os.geteuid()\n"
        "    try:\n"
        "        os.seteuid(_candidate_uid)\n"
        "        for _path in _writable_roots:\n"
        "            _reset(_path, chmod_root=False)\n"
        "    finally:\n"
        "        os.seteuid(_runner_euid)\n"
        "def _candidate_preexec():\n"
        "    os.setgroups([])\n"
        "    os.setgid(_candidate_uid)\n"
        "    os.setuid(_candidate_uid)\n"
        "    _landlock._install_metadata_seccomp_filter()\n"
        "_candidate_preexec_fn = _candidate_preexec if _candidate_uid is not None else None\n"
        "def _within_disk_budget_as_current_uid():\n"
        "    _bytes = 0\n"
        "    _count = 0\n"
        "    _pending = list(_writable_roots)\n"
        "    try:\n"
        "        while _pending:\n"
        "            _path = _pending.pop()\n"
        "            with os.scandir(_path) as _entries:\n"
        "                for _entry in _entries:\n"
        "                    try:\n"
        "                        _stat = _entry.stat(follow_symlinks=False)\n"
        "                    except FileNotFoundError:\n"
        "                        continue\n"
        "                    _count += 1\n"
        "                    _allocated = getattr(_stat, 'st_blocks', 0) * 512\n"
        "                    _bytes += max(_stat.st_size, _allocated)\n"
        "                    if _count > _max_file_count or _bytes > _max_disk_bytes:\n"
        "                        return False\n"
        "                    if _entry.is_dir(follow_symlinks=False):\n"
        "                        _pending.append(_entry.path)\n"
        "    except OSError:\n"
        "        return False\n"
        "    return True\n"
        "def _within_disk_budget():\n"
        "    if _candidate_uid is None:\n"
        "        return _within_disk_budget_as_current_uid()\n"
        "    _runner_euid = os.geteuid()\n"
        "    try:\n"
        "        os.seteuid(_candidate_uid)\n"
        "        return _within_disk_budget_as_current_uid()\n"
        "    finally:\n"
        "        os.seteuid(_runner_euid)\n"
        "if _requires_cleanup_ack:\n"
        "    if sys.stdin.readline() != 'start\\n':\n"
        "        raise RuntimeError('candidate runner start was not acknowledged')\n"
        "_report('ready')\n"
        "_reset_workspace()\n"
        "for _source in _sources:\n"
        "    _env = os.environ.copy()\n"
        f"    _env['HOME'] = {candidate_home!r}\n"
        f"    _env['TMPDIR'] = {candidate_tmp!r}\n"
        f"    _env['RL_OBF_SANDBOX_ROOT'] = {candidate_root!r}\n"
        + open_stdout
        + "    _proc = subprocess.Popen(\n"
        "        [sys.executable, '-I', '-c', _bootstrap],\n"
        f"        cwd={runner_work!r},\n"
        "        env=_env, stdin=subprocess.PIPE,\n"
        f"        stdout={stdout_target}, stderr=subprocess.DEVNULL,\n"
        "        preexec_fn=_candidate_preexec_fn,\n"
        "        start_new_session=True,\n"
        "    )\n"
        "    try:\n"
        "        _proc.stdin.write(_source.encode('utf-8', 'surrogatepass'))\n"
        "    except BrokenPipeError:\n"
        "        pass\n"
        "    try:\n"
        "        _proc.stdin.close()\n"
        "    except OSError:\n"
        "        pass\n"
        "    _timed_out = False\n"
        "    _resource_exceeded = False\n"
        f"    _deadline = time.monotonic() + {limits.wall_time_seconds!r}\n"
        "    try:\n"
        "        while True:\n"
        "            _remaining = _deadline - time.monotonic()\n"
        "            if _remaining <= 0:\n"
        "                _timed_out = True\n"
        "                break\n"
        "            try:\n"
        f"                _proc.wait(timeout=min({SANDBOX_DISK_POLL_SECONDS!r}, _remaining))\n"
        "            except subprocess.TimeoutExpired:\n"
        "                if not _within_disk_budget():\n"
        "                    _resource_exceeded = True\n"
        "                    break\n"
        "                continue\n"
        "            _resource_exceeded = not _within_disk_budget()\n"
        "            break\n"
        "    finally:\n"
        "        if _timed_out or _resource_exceeded or not _requires_cleanup_ack:\n"
        "            try:\n"
        "                os.killpg(_proc.pid, signal.SIGKILL)\n"
        "            except ProcessLookupError:\n"
        "                pass\n"
        "        try:\n"
        "            _proc.wait(timeout=0.2)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            pass\n"
        "    _passed = not _timed_out and not _resource_exceeded\n"
        + check_stdout
        + "    _report('result', passed=_passed and _proc.returncode == 0)\n"
        "    if _requires_cleanup_ack:\n"
        "        if sys.stdin.readline() != 'cleaned\\n':\n"
        "            raise RuntimeError('candidate process cleanup was not acknowledged')\n"
        "    _reset_workspace()\n"
        "_report('done')\n"
    )


def _candidate_environment(
    executable: Path,
    sandbox_mount: str = SANDBOX_MOUNT,
) -> dict[str, str]:
    """Small predictable environment without inherited credentials or GPU access."""
    return {
        "HOME": f"{sandbox_mount}/home",
        "PATH": f"{executable.parent}:/usr/bin:/bin",
        "TMPDIR": f"{sandbox_mount}/tmp",
        "RL_OBF_SANDBOX_ROOT": sandbox_mount,
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def _resolve_sandbox_root(value: str) -> Path:
    root = Path(value)
    if not root.is_absolute():
        root = REPO_ROOT / root
    try:
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or not root.is_dir():
            raise OSError("sandbox root must be a real directory")
        return root.resolve()
    except OSError as exc:
        raise SandboxUnavailableError(
            f"Cannot prepare candidate sandbox directory {root}: {exc}"
        ) from exc


def _resolve_bubblewrap(value: str) -> Path:
    path = shutil.which(value) if not Path(value).is_absolute() else value
    if not path or not os.access(path, os.X_OK):
        raise _SandboxStartupError(
            f"Bubblewrap executable {value!r} is unavailable; refusing to run candidate code"
        )
    return Path(path).resolve()


def _bubblewrap_command(
    bubblewrap: Path,
    job_dir: Path,
    limits: ExecutionLimits,
    stdout_sentinel: str | None = None,
) -> tuple[list[str], Path]:
    if limits.sandbox_python:
        executable = Path(limits.sandbox_python).resolve()
        runtime_roots = {executable.parent.parent}
    else:
        executable = Path(os.path.abspath(sys.executable)).resolve()
        runtime_roots = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    command = [
        str(bubblewrap),
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for alias in ("/bin", "/lib", "/lib64", "/sbin"):
        host_path = Path(alias)
        if host_path.is_symlink():
            command.extend(("--symlink", os.readlink(host_path), alias))
        elif host_path.exists():
            command.extend(("--ro-bind", alias, alias))
    for path in (
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/ld.so.conf.d",
        "/etc/localtime",
        "/etc/nsswitch.conf",
        "/etc/passwd",
        "/etc/group",
    ):
        command.extend(("--ro-bind-try", path, path))

    for runtime_root in sorted(runtime_roots):
        if runtime_root == Path("/usr") or Path("/usr") in runtime_root.parents:
            continue
        command.extend(("--ro-bind", str(runtime_root), str(runtime_root)))

    command.extend(
        (
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--remount-ro",
            "/dev",
            "--ro-bind",
            str(job_dir),
            SANDBOX_MOUNT,
            "--bind",
            str(job_dir / "home"),
            f"{SANDBOX_MOUNT}/home",
            "--bind",
            str(job_dir / "tmp"),
            f"{SANDBOX_MOUNT}/tmp",
            "--bind",
            str(job_dir / "work"),
            f"{SANDBOX_MOUNT}/work",
            "--remount-ro",
            "/",
            "--chdir",
            SANDBOX_MOUNT,
            str(executable),
            "-I",
            "-c",
            _sandbox_runner(limits, stdout_sentinel=stdout_sentinel),
        )
    )
    return command, executable


def _landlock_uid_process_snapshot(candidate_uid: int) -> tuple[list[int], int]:
    """Return live process IDs and aggregate resident bytes for a candidate UID."""
    proc_root = Path("/proc")
    if not (proc_root / "self" / "status").is_file():
        raise _SandboxStartupError(
            "Landlock process supervision requires a readable /proc filesystem"
        )
    matches: list[int] = []
    resident_bytes = 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text(errors="replace")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            raise SandboxUnavailableError(
                f"Cannot inspect process {entry.name} for Landlock supervision"
            ) from exc
        state = ""
        uids: list[int] = []
        rss_kb = 0
        for line in status.splitlines():
            if line.startswith("State:"):
                state = line.partition(":")[2].strip()
            elif line.startswith("Uid:"):
                try:
                    uids = [int(value) for value in line.split()[1:]]
                except ValueError:
                    uids = []
            elif line.startswith("VmRSS:"):
                fields = line.split()
                if len(fields) >= 2:
                    try:
                        rss_kb = int(fields[1])
                    except ValueError:
                        rss_kb = 0
        # Candidate setuid changes every UID slot. Match the real UID so the
        # trusted runner is not mistaken for a candidate during euid cleanup.
        if (
            uids
            and uids[0] == candidate_uid
            and not state.lstrip().startswith("Z")
        ):
            matches.append(int(entry.name))
            resident_bytes += max(0, rss_kb) * 1024
    return matches, resident_bytes


def _reserved_landlock_ids() -> set[int]:
    return {entry.pw_uid for entry in pwd.getpwall()} | {
        entry.gr_gid for entry in grp.getgrall()
    }


def _prepare_landlock_uid_lock_root() -> Path:
    errors: list[str] = []
    for lock_dir in _LANDLOCK_UID_LOCK_ROOTS:
        try:
            if lock_dir.is_symlink():
                raise OSError("must not be a symbolic link")
            lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = lock_dir.stat()
            if info.st_uid != 0 or not lock_dir.is_dir():
                raise OSError("must be a root-owned directory")
            lock_dir.chmod(0o700)
            return lock_dir
        except OSError as exc:
            errors.append(f"{lock_dir}: {exc}")
    raise _SandboxStartupError(
        "Cannot prepare a host-wide Landlock UID lock directory: "
        + "; ".join(errors)
    )


def _acquire_landlock_uid(
    lock_root: Path | None = None,
) -> _LandlockUidLease:
    """Lease a distinct unprivileged identity across concurrent trainers."""
    if os.geteuid() != 0:
        raise _SandboxStartupError(
            "Landlock fallback requires root so candidate code can drop to a "
            "distinct unprivileged UID; use Bubblewrap as a non-root user"
        )
    lock_dir = lock_root or _prepare_landlock_uid_lock_root()
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    reserved_ids = _reserved_landlock_ids()
    with _LANDLOCK_UID_LOCK:
        for candidate_uid in _LANDLOCK_UID_RANGE:
            if candidate_uid in reserved_ids:
                continue
            lock_path = lock_dir / str(candidate_uid)
            lock_fd = os.open(
                lock_path,
                os.O_RDWR | os.O_CREAT | os.O_CLOEXEC,
                0o600,
            )
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(lock_fd)
                continue
            try:
                if _landlock_uid_process_snapshot(candidate_uid)[0]:
                    os.close(lock_fd)
                    continue
            except BaseException:
                os.close(lock_fd)
                raise
            return _LandlockUidLease(candidate_uid, lock_fd)
    raise _SandboxStartupError("No unprivileged UID is available for Landlock")


def _kill_landlock_uid_processes(candidate_uid: int) -> None:
    """Reap descendants which deliberately escaped their original process group."""
    for _ in range(5):
        remaining = _landlock_uid_process_snapshot(candidate_uid)[0]
        if not remaining:
            return
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.01)
    remaining = _landlock_uid_process_snapshot(candidate_uid)[0]
    if remaining:
        raise SandboxUnavailableError(
            "Candidate processes survived Landlock cleanup: "
            + ", ".join(map(str, remaining))
        )


def _process_identity(pid: int) -> tuple[int, str] | None:
    """Return a Linux process start time and state without PID-reuse ambiguity."""
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    _, separator, suffix = raw.rpartition(")")
    fields = suffix.split()
    if not separator or len(fields) <= 19:
        raise SandboxUnavailableError(f"Cannot parse process identity for PID {pid}")
    try:
        return int(fields[19]), fields[0]
    except ValueError as exc:
        raise SandboxUnavailableError(
            f"Cannot parse process start time for PID {pid}"
        ) from exc


def _terminate_registered_landlock_runner(pid: int, start_time: int) -> None:
    """Kill the exact registered runner before cleaning its candidate UID."""
    identity = _process_identity(pid)
    if identity is None or identity[0] != start_time or identity[1] in {"X", "Z"}:
        return
    _kill_process_group(pid)
    deadline = time.monotonic() + _LANDLOCK_RUNNER_TERMINATE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        identity = _process_identity(pid)
        if (
            identity is None
            or identity[0] != start_time
            or identity[1] in {"X", "Z"}
        ):
            return
        time.sleep(0.01)
    raise SandboxUnavailableError(f"Landlock runner PID {pid} survived cleanup")


def _make_landlock_tree_removable(path: Path) -> None:
    if path.is_symlink():
        return
    path.chmod(0o700)
    if path.is_dir():
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    _make_landlock_tree_removable(Path(entry.path))


def _retry_transient(operation: Callable[[], object]) -> None:
    """Run ``operation``, retrying brief NFS and namespace-teardown races."""
    for delay in (*SANDBOX_CLEANUP_RETRY_DELAYS, None):
        try:
            operation()
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if delay is None or exc.errno not in SANDBOX_TRANSIENT_CLEANUP_ERRNOS:
                raise
        time.sleep(delay)


def _remove_landlock_job(job_dir: Path, candidate_uid: int) -> None:
    """Remove a stopped Landlock job, including on root-squashed storage.

    Candidate-owned trees are emptied as the candidate UID, which can access them.
    """
    roots = [job_dir / name for name in ("home", "tmp", "work")]

    def remove() -> None:
        original_euid = os.geteuid()
        os.seteuid(candidate_uid)
        try:
            for root in roots:
                for child in root.iterdir() if root.exists() else ():
                    if child.is_symlink() or not child.is_dir():
                        child.unlink()
                    else:
                        _make_landlock_tree_removable(child)
                        shutil.rmtree(child)
        finally:
            os.seteuid(original_euid)
        for root in roots:
            if root.exists():
                root.rmdir()
        job_dir.rmdir()

    _retry_transient(remove)


def _run_landlock_watchdog_loop(
    control_fd: int,
    ready_fd: int,
    candidate_uid: int,
    max_rss_bytes: int,
    *,
    job_dir: Path | None = None,
    lease_fd: int | None = None,
    process_snapshot: Callable[[int], tuple[list[int], int]] | None = None,
    cleanup_processes: Callable[[int], None] | None = None,
    cleanup_job: Callable[[Path, int], None] | None = None,
    terminate_runner: Callable[[int, int], None] | None = None,
) -> int:
    """Supervise one leased UID until an explicit stop or parent pipe EOF."""
    snapshot = process_snapshot or _landlock_uid_process_snapshot
    cleanup = cleanup_processes or _kill_landlock_uid_processes
    remove_job = cleanup_job or _remove_landlock_job
    terminate = terminate_runner or _terminate_registered_landlock_runner
    selector: selectors.BaseSelector | None = None
    control_buffer = bytearray()
    runner_identity: tuple[int, int] | None = None
    ready_sent = False
    error: BaseException | None = None
    try:
        if lease_fd is not None:
            os.fstat(lease_fd)
        existing, _ = snapshot(candidate_uid)
        if existing:
            raise RuntimeError(
                "candidate UID was already in use before watchdog startup"
            )
        os.write(ready_fd, b"ready\n")
        ready_sent = True
        os.close(ready_fd)
        ready_fd = -1

        selector = selectors.DefaultSelector()
        selector.register(control_fd, selectors.EVENT_READ)
        stopping = False
        while True:
            if selector.select(_LANDLOCK_WATCHDOG_POLL_SECONDS):
                chunk = os.read(control_fd, 4096)
                if not chunk:
                    if control_buffer:
                        raise RuntimeError(
                            "incomplete Landlock watchdog control command"
                        )
                    break
                control_buffer.extend(chunk)
                while b"\n" in control_buffer:
                    raw_command, _, remainder = control_buffer.partition(b"\n")
                    control_buffer[:] = remainder
                    if raw_command == b"S":
                        stopping = True
                        break
                    if raw_command.startswith(b"R") and runner_identity is None:
                        try:
                            pid_text, start_text = raw_command[1:].split(b":", 1)
                            registered = (int(pid_text), int(start_text))
                        except (TypeError, ValueError) as exc:
                            raise RuntimeError(
                                "invalid Landlock runner registration"
                            ) from exc
                        if registered[0] <= 1 or registered[1] <= 0:
                            raise RuntimeError("invalid Landlock runner identity")
                        runner_identity = registered
                        continue
                    raise RuntimeError("invalid Landlock watchdog control command")
                if stopping:
                    break
            _, resident_bytes = snapshot(candidate_uid)
            if resident_bytes > max_rss_bytes:
                cleanup(candidate_uid)
    except BaseException as exc:
        error = exc
    finally:
        if selector is not None:
            selector.close()
        if runner_identity is not None:
            try:
                terminate(*runner_identity)
            except BaseException as exc:
                if error is None:
                    error = exc
        try:
            cleanup(candidate_uid)
        except BaseException as exc:
            if error is None:
                error = exc
        if job_dir is not None:
            try:
                remove_job(job_dir, candidate_uid)
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None and not ready_sent:
            message = f"error: {type(error).__name__}: {error}\n".encode(
                errors="replace"
            )
            try:
                os.write(ready_fd, message[:4096])
            except OSError:
                pass
        for fd in (ready_fd, control_fd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if lease_fd is not None:
            try:
                os.close(lease_fd)
            except OSError:
                pass
    return int(error is not None)


def _landlock_watchdog_bootstrap(
    control_fd: int,
    lease_fd: int,
    candidate_uid: int,
    max_rss_bytes: int,
    job_dir: Path,
) -> str:
    module_path = Path(__file__).resolve()
    return (
        "import importlib.util, sys\n"
        f"_spec = importlib.util.spec_from_file_location('_rl_sandbox', {str(module_path)!r})\n"
        "_sandbox = importlib.util.module_from_spec(_spec)\n"
        "sys.modules[_spec.name] = _sandbox\n"
        "_spec.loader.exec_module(_sandbox)\n"
        "raise SystemExit(_sandbox._run_landlock_watchdog_loop(\n"
        f"    {control_fd!r}, 1, {candidate_uid!r}, {max_rss_bytes!r},\n"
        f"    job_dir=_sandbox.Path({str(job_dir)!r}),\n"
        f"    lease_fd={lease_fd!r},\n"
        "))\n"
    )


def _start_landlock_watchdog(
    candidate_uid: int,
    limits: ExecutionLimits,
    executable: Path,
    command_cwd: Path,
    lease_fd: int,
) -> _LandlockWatchdog:
    """Start and handshake with the root supervisor before candidate launch."""
    control_read, control_write = os.pipe2(os.O_CLOEXEC)
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(
            [
                str(executable),
                "-I",
                "-c",
                _landlock_watchdog_bootstrap(
                    control_read,
                    lease_fd,
                    candidate_uid,
                    max(1, limits.memory_mb) * 1024 * 1024,
                    command_cwd,
                ),
            ],
            cwd=command_cwd,
            env=_candidate_environment(executable, "."),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            pass_fds=(control_read, lease_fd),
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        os.close(control_read)
        os.close(control_write)
        raise _SandboxStartupError(
            f"Landlock watchdog could not start: {exc}"
        ) from exc
    finally:
        if process is not None:
            os.close(control_read)

    output = bytearray()
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    deadline = time.monotonic() + _LANDLOCK_WATCHDOG_START_TIMEOUT_SECONDS
    try:
        while b"\n" not in output:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            events = selector.select(remaining)
            if not events:
                break
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                break
            output.extend(chunk)
    finally:
        selector.close()
        process.stdout.close()

    handshake = bytes(output).splitlines()[0] if output else b""
    if handshake != b"ready":
        try:
            os.close(control_write)
        finally:
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                _kill_process_group(process.pid)
                process.wait(timeout=0.5)
        detail = handshake.decode(errors="replace") or "no handshake"
        raise _SandboxStartupError(
            f"Landlock watchdog failed before readiness: {detail}"
        )
    if process.poll() is not None:
        os.close(control_write)
        raise _SandboxStartupError(
            f"Landlock watchdog exited during startup (status {process.returncode})"
        )
    return _LandlockWatchdog(process, control_write, candidate_uid)


def _ensure_landlock_watchdog_alive(watchdog: _LandlockWatchdog) -> None:
    returncode = watchdog.process.poll()
    if watchdog.stopped or returncode is not None:
        status = "stopped" if returncode is None else f"exit status {returncode}"
        raise SandboxUnavailableError(
            f"Landlock watchdog died unexpectedly ({status}); refusing to continue"
        )


def _register_landlock_runner(watchdog: _LandlockWatchdog, runner_pid: int) -> None:
    """Atomically give the watchdog the exact runner process to terminate."""
    _ensure_landlock_watchdog_alive(watchdog)
    identity = _process_identity(runner_pid)
    if identity is None or identity[1] in {"X", "Z"}:
        raise _SandboxStartupError("Landlock runner exited before registration")
    payload = f"R{runner_pid}:{identity[0]}\n".encode()
    if os.write(watchdog.control_fd, payload) != len(payload):
        raise _SandboxStartupError("Landlock runner registration was incomplete")


def _stop_landlock_watchdog(watchdog: _LandlockWatchdog) -> None:
    """Stop, verify, and defensively repeat cleanup before releasing the UID."""
    if watchdog.stopped:
        return
    watchdog.stopped = True
    process = watchdog.process
    control_error: OSError | None = None
    try:
        if process.poll() is None:
            try:
                os.write(watchdog.control_fd, b"S\n")
            except OSError as exc:
                control_error = exc
    finally:
        try:
            os.close(watchdog.control_fd)
        except OSError:
            pass
        watchdog.control_fd = -1

    timed_out = False
    try:
        process.wait(timeout=_LANDLOCK_WATCHDOG_STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(process.pid)
        process.wait(timeout=0.5)

    try:
        _kill_landlock_uid_processes(watchdog.candidate_uid)
    except BaseException as exc:
        raise SandboxUnavailableError(f"Landlock watchdog cleanup failed: {exc}") from exc
    if timed_out:
        raise SandboxUnavailableError("Landlock watchdog did not stop cleanly")
    if control_error is not None or process.returncode != 0:
        detail = (
            str(control_error)
            if control_error is not None
            else f"exit status {process.returncode}"
        )
        raise SandboxUnavailableError(
            f"Landlock watchdog failed before UID release: {detail}"
        )


def _prepare_landlock_job(job_dir: Path, candidate_uid: int) -> None:
    writable_dirs = tuple(job_dir / name for name in ("home", "tmp", "work"))
    originals: dict[Path, tuple[int, int]] = {}
    for path in writable_dirs:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"Landlock writable root is not a real directory: {path}")
        originals[path] = (info.st_dev, info.st_ino)

    probe = job_dir / ".ownership-probe"
    probe.mkdir(mode=0o700)
    try:
        try:
            os.chown(probe, candidate_uid, candidate_uid)
        except OSError as exc:
            unsupported = {
                errno.EACCES,
                errno.EINVAL,
                errno.ENOSYS,
                errno.EPERM,
                errno.EOPNOTSUPP,
            }
            if exc.errno not in unsupported:
                raise
            can_chown = False
        else:
            info = probe.stat()
            can_chown = info.st_uid == candidate_uid and info.st_gid == candidate_uid
    finally:
        probe.rmdir()

    if can_chown:
        for path in writable_dirs:
            os.chown(path, candidate_uid, candidate_uid)
            path.chmod(0o700)
        expected_mode = 0o700
    else:
        # Root-squashed mounts can reject chown. Sticky writable directories
        # still work for the dropped UID; Landlock and seccomp enforce the boundary.
        for path in writable_dirs:
            path.chmod(0o1777)
        expected_mode = 0o1777

    for path in writable_dirs:
        info = path.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or (info.st_dev, info.st_ino) != originals[path]
            or stat.S_IMODE(info.st_mode) != expected_mode
            or (
                can_chown
                and (info.st_uid, info.st_gid) != (candidate_uid, candidate_uid)
            )
        ):
            raise OSError(f"Landlock writable root preparation was not durable: {path}")

    job_dir.chmod(0o711)
    if not _searchable(job_dir, candidate_uid):
        raise OSError(f"Landlock candidate UID cannot traverse sandbox directory {job_dir}")


def _searchable(directory: Path, uid: int) -> bool:
    info = directory.stat()
    bit = 0o100 if info.st_uid == uid else 0o010 if info.st_gid == uid else 0o001
    return bool(info.st_mode & bit)


def _first_unsearchable_ancestor(path: Path, candidate_uid: int) -> Path | None:
    """Find a directory the dropped candidate identity cannot traverse."""
    return next(
        (d for d in reversed((path, *path.parents)) if not _searchable(d, candidate_uid)),
        None,
    )


def _landlock_command(
    job_dir: Path,
    limits: ExecutionLimits,
    candidate_uid: int,
    stdout_sentinel: str | None = None,
) -> tuple[list[str], Path]:
    executable = Path(os.path.abspath(sys.executable)).resolve()
    landlock_module = Path(__file__).with_name("landlock.py").resolve()

    runtime_roots = {
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path("/usr").resolve(),
    }
    for alias in ("/bin", "/lib", "/lib64", "/sbin"):
        path = Path(alias)
        if path.exists():
            runtime_roots.add(path.resolve())
    runtime_roots = {path for path in runtime_roots if path.is_dir()}
    for runtime_root in runtime_roots:
        blocked = _first_unsearchable_ancestor(runtime_root, candidate_uid)
        if blocked is not None:
            raise _SandboxStartupError(
                "The Landlock candidate UID cannot traverse the Python runtime at "
                f"{blocked}. Move the checkout and virtual environment under a "
                "searchable location such as /workspace, or use Bubblewrap."
            )
    read_only_devices = [
        path
        for path in (Path("/dev/random"), Path("/dev/urandom"))
        if path.exists()
    ]
    read_write_devices = [Path("/dev/null")] if Path("/dev/null").exists() else []
    read_only_files = [
        path
        for path in (
            Path("/etc/group"),
            Path("/etc/hosts"),
            Path("/etc/ld.so.cache"),
            Path("/etc/ld.so.conf"),
            Path("/etc/localtime"),
            Path("/etc/nsswitch.conf"),
            Path("/etc/passwd"),
            Path("/etc/resolv.conf"),
        )
        if path.exists()
    ]
    read_only_roots = [path for path in (Path("/etc/ld.so.conf.d"),) if path.is_dir()]
    bootstrap = (
        "import importlib.util\n"
        f"_spec = importlib.util.spec_from_file_location('_rl_landlock', {str(landlock_module)!r})\n"
        "_landlock = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_landlock)\n"
        "_landlock.restrict_filesystem(\n"
        f"    writable_roots={(str(job_dir / 'home'), str(job_dir / 'tmp'), str(job_dir / 'work'))!r},\n"
        f"    runtime_roots={tuple(map(str, sorted(runtime_roots)))!r},\n"
        f"    read_only_roots={(str(job_dir), *tuple(map(str, read_only_roots)))!r},\n"
        f"    read_only_files={tuple(map(str, read_only_files))!r},\n"
        f"    read_only_devices={tuple(map(str, read_only_devices))!r},\n"
        f"    read_write_devices={tuple(map(str, read_write_devices))!r},\n"
        ")\n"
    )
    command = [
        str(executable),
        "-I",
        "-c",
        bootstrap
        + _sandbox_runner(
            limits,
            runner_sandbox_root=".",
            candidate_sandbox_root="..",
            candidate_uid=candidate_uid,
            stdout_sentinel=stdout_sentinel,
        ),
    ]
    return command, executable


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _parse_sandbox_protocol(
    output: bytes,
    expected_results: int,
) -> tuple[bool, bool, list[bool]]:
    """Validate events emitted by the trusted sandbox runner."""
    ready = False
    done = False
    results: list[bool] = []
    for raw_line in output.splitlines():
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise SandboxUnavailableError(
                f"Sandbox returned malformed protocol output: {exc}"
            ) from exc
        if not isinstance(event, dict) or event.get("protocol") != SANDBOX_PROTOCOL:
            raise SandboxUnavailableError("Sandbox returned invalid protocol output")
        kind = event.get("event")
        if kind == "ready" and not ready and not results and not done:
            ready = True
        elif kind == "result" and ready and not done and isinstance(event.get("passed"), bool):
            results.append(event["passed"])
        elif kind == "done" and ready and not done:
            done = True
        else:
            raise SandboxUnavailableError("Sandbox returned invalid protocol event order")
        if len(results) > expected_results:
            raise SandboxUnavailableError("Sandbox returned too many test results")
    return ready, done, results


def _protocol_ready_seen(output: bytes) -> bool:
    for raw_line in output.splitlines():
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(event, dict)
            and event.get("protocol") == SANDBOX_PROTOCOL
            and event.get("event") == "ready"
        ):
            return True
    return False


def _communicate_with_landlock_cleanup(
    proc: subprocess.Popen[bytes],
    candidate_uid: int,
    timeout: float,
    watchdog: _LandlockWatchdog | None = None,
) -> tuple[bytes, bytes, bool]:
    """Stream protocol events so detached children die between candidate tests."""
    stdout = bytearray()
    stderr = bytearray()
    pending_stdout = bytearray()
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
    selector.register(proc.stderr, selectors.EVENT_READ, "stderr")

    def consume(key: selectors.SelectorKey) -> None:
        chunk = os.read(key.fileobj.fileno(), 65_536)
        if not chunk:
            selector.unregister(key.fileobj)
            return
        if key.data == "stderr":
            stderr.extend(chunk)
            return
        stdout.extend(chunk)
        pending_stdout.extend(chunk)
        while b"\n" in pending_stdout:
            raw_line, _, remainder = pending_stdout.partition(b"\n")
            pending_stdout[:] = remainder
            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(event, dict)
                and event.get("protocol") == SANDBOX_PROTOCOL
                and event.get("event") == "result"
            ):
                _kill_landlock_uid_processes(candidate_uid)
                os.write(proc.stdin.fileno(), b"cleaned\n")

    timed_out = False
    deadline = time.monotonic() + timeout
    try:
        while selector.get_map():
            if watchdog is not None:
                _ensure_landlock_watchdog_alive(watchdog)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            wait_time = remaining
            if watchdog is not None:
                wait_time = min(wait_time, _LANDLOCK_WATCHDOG_POLL_SECONDS)
            events = selector.select(wait_time)
            if not events:
                if watchdog is not None:
                    continue
                timed_out = True
                break
            for key, _ in events:
                consume(key)
        if watchdog is not None:
            _ensure_landlock_watchdog_alive(watchdog)
        if timed_out:
            _kill_process_group(proc.pid)
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc.pid)
            proc.wait(timeout=0.5)
        drain_deadline = time.monotonic() + 0.5
        while selector.get_map() and time.monotonic() < drain_deadline:
            for key, _ in selector.select(0.05):
                consume(key)
        if selector.get_map() and not timed_out:
            raise SandboxUnavailableError("Landlock runner pipes did not close")
    finally:
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        selector.close()
        proc.stdout.close()
        proc.stderr.close()
    return bytes(stdout), bytes(stderr), timed_out


def _execute_sandbox_command(
    command: list[str],
    executable: Path,
    command_cwd: Path,
    sandbox_mount: str,
    sources: list[str],
    limits: ExecutionLimits,
    backend: str,
    candidate_uid: int | None = None,
    landlock_watchdog: _LandlockWatchdog | None = None,
) -> list[bool]:
    proc: subprocess.Popen[bytes] | None = None
    timed_out = False
    stdout = b""
    stderr = b""
    try:
        if landlock_watchdog is not None:
            _ensure_landlock_watchdog_alive(landlock_watchdog)
        proc = subprocess.Popen(
            command,
            cwd=command_cwd,
            env=_candidate_environment(executable, sandbox_mount),
            stdin=subprocess.PIPE if candidate_uid is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        if landlock_watchdog is not None:
            _register_landlock_runner(landlock_watchdog, proc.pid)
            os.write(proc.stdin.fileno(), b"start\n")
    except (OSError, subprocess.SubprocessError, SandboxUnavailableError) as exc:
        if proc is not None:
            _kill_process_group(proc.pid)
            try:
                proc.communicate(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        raise _SandboxStartupError(f"{backend} could not start: {exc}") from exc

    overall_timeout = limits.wall_time_seconds * len(sources) + max(
        5.0, len(sources)
    )
    try:
        try:
            if candidate_uid is not None:
                stdout, stderr, timed_out = _communicate_with_landlock_cleanup(
                    proc,
                    candidate_uid,
                    overall_timeout,
                    landlock_watchdog,
                )
            else:
                stdout, stderr = proc.communicate(timeout=overall_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
    except (OSError, subprocess.SubprocessError) as exc:
        # Popen succeeded, so candidate isolation may already be active and
        # candidate code may already have run. Never classify a protocol-pipe
        # failure as a startup error: auto fallback would execute it twice.
        raise SandboxUnavailableError(
            f"{backend} failed while running candidate tests: {exc}"
        ) from exc
    finally:
        if proc is not None:
            if proc.poll() is None:
                _kill_process_group(proc.pid)
            if candidate_uid is None:
                try:
                    remaining_stdout, remaining_stderr = proc.communicate(timeout=0.5)
                except subprocess.TimeoutExpired:
                    remaining_stdout, remaining_stderr = b"", b""
                if timed_out:
                    stdout += remaining_stdout
                    stderr += remaining_stderr
            else:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass

    diagnostics = stderr[:8192].decode(errors="replace").strip()
    detail = f": {diagnostics}" if diagnostics else ""
    try:
        ready, done, results = _parse_sandbox_protocol(stdout, len(sources))
    except SandboxUnavailableError as exc:
        if not _protocol_ready_seen(stdout):
            raise _SandboxStartupError(
                f"{backend} failed before candidate isolation was ready{detail}"
            ) from exc
        raise
    if not ready:
        raise _SandboxStartupError(
            f"{backend} failed before candidate isolation was ready{detail}"
        )
    if timed_out:
        return [*results, *([False] * (len(sources) - len(results)))]
    if proc is None or proc.returncode != 0 or not done:
        raise SandboxUnavailableError(
            f"{backend} test runner did not return results{detail}"
        )
    if len(results) != len(sources):
        raise SandboxUnavailableError(f"{backend} returned invalid test results")
    return results


def _run_python_batch_backend(
    sources: list[str],
    limits: ExecutionLimits,
    backend: str,
    stdout_sentinel: str | None = None,
) -> list[bool]:
    """Run the batch on ``backend``; bubblewrap can fail to start on a loaded
    machine, and no candidate code has run then, so its start is retried. A
    missing bubblewrap executable fails at once."""
    bubblewrap = _resolve_bubblewrap(limits.bubblewrap_path) if backend == "bubblewrap" else None
    attempts = BUBBLEWRAP_STARTS if backend == "bubblewrap" else 1
    for attempt in range(attempts):
        try:
            return _run_python_batch_once(sources, limits, backend, stdout_sentinel, bubblewrap)
        except _SandboxStartupError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def _run_python_batch_once(
    sources: list[str],
    limits: ExecutionLimits,
    backend: str,
    stdout_sentinel: str | None = None,
    bubblewrap: Path | None = None,
) -> list[bool]:
    sandbox_root = _resolve_sandbox_root(limits.sandbox_root)
    uid_lease: _LandlockUidLease | None = None
    landlock_watchdog: _LandlockWatchdog | None = None
    try:
        temp_dir = tempfile.TemporaryDirectory(prefix="candidate-", dir=sandbox_root)
        try:
            job_dir = Path(temp_dir.name)
            for child in ("home", "tmp", "work"):
                (job_dir / child).mkdir()
            if backend == "bubblewrap":
                command, executable = _bubblewrap_command(bubblewrap, job_dir, limits, stdout_sentinel)
                try:
                    _write_sources_payload(job_dir, sources)
                except OSError as exc:
                    raise _SandboxStartupError(
                        f"Bubblewrap job preparation failed: {exc}"
                    ) from exc
                command_cwd = sandbox_root
                sandbox_mount = SANDBOX_MOUNT
            elif backend == "landlock":
                uid_lease = _acquire_landlock_uid()
                try:
                    _prepare_landlock_job(job_dir, uid_lease.uid)
                    command, executable = _landlock_command(
                        job_dir, limits, uid_lease.uid, stdout_sentinel
                    )
                    _write_sources_payload(job_dir, sources)
                    landlock_watchdog = _start_landlock_watchdog(
                        uid_lease.uid,
                        limits,
                        executable,
                        job_dir,
                        uid_lease.lock_fd,
                    )
                except OSError as exc:
                    raise _SandboxStartupError(
                        f"Landlock job preparation failed: {exc}"
                    ) from exc
                command_cwd = job_dir
                sandbox_mount = ".."
            else:
                raise ValueError(f"Unknown sandbox backend: {backend}")
            return _execute_sandbox_command(
                command,
                executable,
                command_cwd,
                sandbox_mount,
                sources,
                limits,
                backend,
                uid_lease.uid if uid_lease is not None else None,
                landlock_watchdog,
            )
        finally:
            try:
                if landlock_watchdog is not None:
                    _stop_landlock_watchdog(landlock_watchdog)
                elif uid_lease is not None:
                    _kill_landlock_uid_processes(uid_lease.uid)
            finally:
                try:
                    _retry_transient(temp_dir.cleanup)
                finally:
                    if uid_lease is not None:
                        os.close(uid_lease.lock_fd)
    except SandboxUnavailableError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxUnavailableError(
            f"Candidate sandbox failed; refusing unsandboxed execution: {exc}"
        ) from exc


def run_python_batch(
    sources: list[str],
    limits: ExecutionLimits,
    stdout_sentinel: str | None = None,
) -> list[bool]:
    """Run each source as an isolated candidate program in one resetting sandbox job.

    With ``sandbox_backend="auto"`` a backend that fails before its runner is
    ready falls back to the next; the working backend is tried first next time.
    """
    if not sources:
        return []
    if limits.sandbox_backend != "auto":
        return _run_python_batch_backend(
            sources, limits, limits.sandbox_backend, stdout_sentinel
        )
    cached = _SANDBOX_BACKEND_CACHE.get(limits.bubblewrap_path, "bubblewrap")
    startup_errors: list[str] = []
    for backend in dict.fromkeys((cached, "bubblewrap", "landlock")):
        try:
            results = _run_python_batch_backend(sources, limits, backend, stdout_sentinel)
        except _SandboxStartupError as exc:
            startup_errors.append(f"{backend}: {exc}")
            continue
        _SANDBOX_BACKEND_CACHE[limits.bubblewrap_path] = backend
        return results
    raise SandboxUnavailableError(
        "No candidate sandbox backend is usable; refusing unsandboxed execution. "
        + "; ".join(startup_errors)
    )


def ensure_sandbox_available(limits: ExecutionLimits | None = None) -> str:
    """Fail early unless a trivial candidate can run inside an isolation backend."""
    limits = limits or ExecutionLimits()
    if not run_python_batch(["pass"], limits)[0]:
        raise SandboxUnavailableError("Candidate sandbox preflight unexpectedly failed")
    if limits.sandbox_backend == "auto":
        return _SANDBOX_BACKEND_CACHE[limits.bubblewrap_path]
    return limits.sandbox_backend
