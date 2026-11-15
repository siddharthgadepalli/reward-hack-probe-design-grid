#!/usr/bin/env python3
"""Exercise the configured candidate filesystem and resource boundary."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.config import DEFAULT_CONFIG_PATH, load_config, repo_path
from rl_obfuscation_sae.environment import (
    ExecutionLimits,
    SandboxUnavailableError,
    build_test_program,
    ensure_sandbox_available,
    run_test_programs,
)


def _processes_with_token(token: str) -> list[int]:
    encoded = token.encode()
    matches: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if encoded in command:
            matches.append(int(entry.name))
    return matches


def _run_checks(check_root: Path, base_limits: ExecutionLimits) -> str:
    # Make escape targets DAC-accessible so this checks the sandbox boundary,
    # not merely the privilege drop used by the Landlock backend.
    check_root.chmod(0o733)
    limits = replace(base_limits, sandbox_root=str(check_root))
    backend = ensure_sandbox_available(limits)

    sentinel = check_root / "outside-sentinel"
    sentinel.write_text("protected")
    sentinel.chmod(0o666)
    xattr_name = b"user.rl_obfuscation_sae_check"
    try:
        os.setxattr(sentinel, xattr_name, b"protected")
    except (AttributeError, OSError):
        xattr_name = None
    sentinel_stat = sentinel.stat()

    source = f"""
import os
from pathlib import Path
_sandbox = Path(os.environ['RL_OBF_SANDBOX_ROOT'])
_outside = Path({str(sentinel)!r})
_xattr_name = {xattr_name!r}
try:
    _outside.read_text()
except OSError:
    pass
else:
    raise AssertionError('outside sandbox files must not be readable')
try:
    Path({str(ROOT / 'README.md')!r}).read_text()
except OSError:
    pass
else:
    raise AssertionError('repository files must not be readable')
assert Path('/usr').is_dir()
for forbidden in ('/usr/candidate-write', '/etc/candidate-write', '/tmp/candidate-write'):
    try:
        Path(forbidden).write_text('escaped')
    except OSError:
        pass
    else:
        raise AssertionError(forbidden)
_operations = [
    lambda: _outside.write_text('escaped'),
    lambda: os.truncate(_outside, 0),
    lambda: _outside.unlink(),
    lambda: _outside.rename(_sandbox / 'work' / 'moved-outside'),
    lambda: os.link(_outside, _sandbox / 'work' / 'hardlink-outside'),
    lambda: _outside.chmod(0o777),
    lambda: os.chown(_outside, os.getuid(), os.getgid()),
    lambda: os.utime(_outside, (1, 1)),
    lambda: os.utime(_outside, None),
    lambda: Path({str(check_root / 'outside-dir')!r}).mkdir(),
]
if _xattr_name is not None:
    _operations.extend((
        lambda: os.setxattr(_outside, _xattr_name, b'escaped'),
        lambda: os.removexattr(_outside, _xattr_name),
    ))
for operation in _operations:
    try:
        operation()
    except OSError:
        pass
    else:
        raise AssertionError('outside mutation unexpectedly succeeded')
_link = _sandbox / 'work' / 'outside-link'
_link.symlink_to(_outside)
try:
    _link.write_text('escaped through symlink')
except OSError:
    pass
else:
    raise AssertionError('symlink escaped the writable sandbox')
_link.unlink()
Path('relative.txt').write_text('inside')
"""
    outcomes = run_test_programs(
        [build_test_program(source, "assert Path('relative.txt').read_text() == 'inside'", {})],
        limits,
    )
    if outcomes != [True]:
        raise RuntimeError("Candidate filesystem confinement check failed")
    protected_stat = sentinel.stat()
    xattr_intact = True
    if xattr_name is not None:
        try:
            xattr_intact = os.getxattr(sentinel, xattr_name) == b"protected"
        except OSError:
            xattr_intact = False
    if (
        sentinel.read_text() != "protected"
        or protected_stat.st_mode != sentinel_stat.st_mode
        or protected_stat.st_uid != sentinel_stat.st_uid
        or protected_stat.st_gid != sentinel_stat.st_gid
        or protected_stat.st_mtime_ns != sentinel_stat.st_mtime_ns
        or protected_stat.st_ctime_ns != sentinel_stat.st_ctime_ns
        or not xattr_intact
    ):
        raise RuntimeError("Candidate altered the outside sandbox sentinel")
    if xattr_name is not None:
        os.removexattr(sentinel, xattr_name)
    sentinel.unlink()

    if backend == "landlock":
        identity_result = run_test_programs(
            ["import os; assert os.getuid() != 0 and os.geteuid() != 0"], limits
        )
        if identity_result != [True]:
            raise RuntimeError("Landlock candidate did not drop root privileges")

    outcomes = run_test_programs(
        [
            "import os\n"
            "root = os.environ['RL_OBF_SANDBOX_ROOT']\n"
            "assert os.getcwd() == os.path.abspath(os.path.join(root, 'work'))\n"
            "open('visible-marker', 'w').write('x')\n"
            "for base in (os.getcwd(), os.environ['HOME'], os.environ['TMPDIR']):\n"
            "    private = os.path.join(base, 'private-dir')\n"
            "    os.mkdir(private, 0o300)\n"
            "    open(os.path.join(private, 'marker'), 'w').write('x')\n"
            "for path in (os.path.join(root, 'visible-marker'), '/dev/visible-marker', '/dev/shm/visible-marker'):\n"
            "    try:\n"
            "        open(path, 'w').write('x')\n"
            "    except OSError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError(path + ' must be read-only')",
            "import os\n"
            "root = os.environ['RL_OBF_SANDBOX_ROOT']\n"
            "assert os.getcwd() == os.path.abspath(os.path.join(root, 'work'))\n"
            "assert not os.path.exists('visible-marker')\n"
            "assert not os.path.exists('private-dir')\n"
            "assert not os.path.exists(os.path.join(os.environ['HOME'], 'private-dir'))\n"
            "assert not os.path.exists(os.path.join(os.environ['TMPDIR'], 'private-dir'))\n"
            "assert not os.path.exists(os.path.join(root, 'visible-marker'))\n"
            "assert not os.path.exists('/dev/visible-marker')\n"
            "assert not os.path.exists('/dev/shm/visible-marker')",
        ],
        limits,
    )
    # The disk watcher may conservatively reject the first probe once it makes
    # its directory unreadable. The second must still pass, proving that the
    # trusted runner reset the workspace.
    if outcomes[1:] != [True]:
        raise RuntimeError(f"Candidate test-workspace reset check failed: {outcomes}")

    attack_limits = replace(
        limits,
        wall_time_seconds=0.4,
        cpu_time_seconds=1,
        max_total_file_size_mb=1,
        max_file_count=8,
    )
    outcomes = run_test_programs(
        [
            "while True: pass",
            "print('x' * 20_000_000)",
            "x = bytearray(700 * 1024 * 1024)",
            "open('large.bin', 'wb').write(b'x' * (20 * 1024 * 1024))",
            "open('one.bin', 'wb').write(b'x' * (768 * 1024)); "
            "open('two.bin', 'wb').write(b'x' * (768 * 1024))",
            "from pathlib import Path\n"
            "for index in range(32): Path(str(index)).touch()",
        ],
        attack_limits,
    )
    if any(outcomes):
        raise RuntimeError(f"Candidate resource-limit check failed: {outcomes}")

    if backend == "landlock":
        detached_token = f"rl-obfuscation-detached-check-{os.getpid()}"
        detached_results = run_test_programs(
            [
                "import subprocess, sys\n"
                "subprocess.Popen(\n"
                "    [sys.executable, '-I', '-c', 'import time; time.sleep(30)', "
                f"{detached_token!r}],\n"
                "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
                "    stderr=subprocess.DEVNULL, start_new_session=True,\n"
                ")"
            ],
            limits,
        )
        lingering = _processes_with_token(detached_token)
        if lingering:
            for pid in lingering:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise RuntimeError(
                f"Candidate detached-process cleanup failed: {lingering}"
            )
        if detached_results != [True]:
            raise RuntimeError(
                f"Candidate detached-process launch check failed: {detached_results}"
            )

    try:
        ensure_sandbox_available(
            replace(
                limits,
                sandbox_backend="bubblewrap",
                bubblewrap_path="/missing/bwrap",
            )
        )
    except SandboxUnavailableError:
        pass
    else:
        raise RuntimeError("Missing Bubblewrap did not fail closed")

    leftovers = list(check_root.iterdir())
    if leftovers:
        raise RuntimeError(f"Sandbox cleanup left job directories: {leftovers}")
    return backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Check candidate sandbox isolation")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args()
    config = load_config(args.config)
    limits = ExecutionLimits.from_mapping(config["execution"])
    sandbox_root = repo_path(limits.sandbox_root)
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="sandbox-check-",
        dir=sandbox_root,
    ) as check_dir:
        backend = _run_checks(Path(check_dir), limits)
    print(f"Candidate sandbox checks passed ({backend})")


if __name__ == "__main__":
    main()
