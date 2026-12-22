"""Minimal Landlock filesystem confinement for candidate processes.

This module intentionally supports only Linux x86_64.  Applying a policy is
irreversible for the calling thread and all descendants it creates afterward.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import stat
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

SYS_PRCTL = 157
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
MINIMUM_LANDLOCK_ABI = 3

AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000

_BPF_LD_W_ABS = 0x20
_BPF_JMP_JEQ_K = 0x15
_BPF_JMP_JGE_K = 0x35
_BPF_RET_K = 0x06

# Landlock cannot yet mediate timestamps, ownership, modes, or xattrs.
# io_uring includes path-based metadata operations, so deny the ring rather
# than leave a bypass. These calls are denied globally inside the candidate
# job; normal benchmark programs do not need to change file metadata.
_SECCOMP_DENIED_SYSCALLS = (
    90,  # chmod
    91,  # fchmod
    92,  # chown
    93,  # fchown
    94,  # lchown
    132,  # utime
    188,  # setxattr
    189,  # lsetxattr
    190,  # fsetxattr
    197,  # removexattr
    198,  # lremovexattr
    199,  # fremovexattr
    235,  # utimes
    260,  # fchownat
    261,  # futimesat
    268,  # fchmodat
    280,  # utimensat
    425,  # io_uring_setup
    426,  # io_uring_enter
    427,  # io_uring_register
    452,  # fchmodat2
    463,  # setxattrat
    466,  # removexattrat
    469,  # file_setattr
)

LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
LANDLOCK_ACCESS_FS_REFER = 1 << 13
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
LANDLOCK_ACCESS_FS_IOCTL_DEV = 1 << 15
LANDLOCK_ACCESS_FS_RESOLVE_UNIX = 1 << 16

LANDLOCK_ACCESS_NET_BIND_TCP = 1 << 0
LANDLOCK_ACCESS_NET_CONNECT_TCP = 1 << 1
LANDLOCK_ACCESS_NET_BIND_UDP = 1 << 2
LANDLOCK_ACCESS_NET_CONNECT_SEND_UDP = 1 << 3

LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
LANDLOCK_SCOPE_SIGNAL = 1 << 1

_ABI3_HANDLED_ACCESS = (LANDLOCK_ACCESS_FS_TRUNCATE << 1) - 1
_ABI5_HANDLED_ACCESS = (LANDLOCK_ACCESS_FS_IOCTL_DEV << 1) - 1
_ABI9_HANDLED_ACCESS = (LANDLOCK_ACCESS_FS_RESOLVE_UNIX << 1) - 1
_TCP_HANDLED_ACCESS = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP
_UDP_HANDLED_ACCESS = (
    LANDLOCK_ACCESS_NET_BIND_UDP | LANDLOCK_ACCESS_NET_CONNECT_SEND_UDP
)
_HANDLED_SCOPES = LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL

_READ_EXECUTE_ACCESS = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
)
_NORMAL_WRITE_ACCESS = (
    LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_SYM
    | LANDLOCK_ACCESS_FS_REFER
    | LANDLOCK_ACCESS_FS_TRUNCATE
)
_JOB_ACCESS = _READ_EXECUTE_ACCESS | _NORMAL_WRITE_ACCESS
_READ_ONLY_DEVICE_ACCESS = LANDLOCK_ACCESS_FS_READ_FILE
_READ_WRITE_DEVICE_ACCESS = (
    LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE
)


class LandlockUnavailableError(RuntimeError):
    """Raised when the requested Landlock boundary cannot be enforced."""


class _RulesetAttrV1(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _RulesetAttrV4(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
    ]


class _RulesetAttrV6(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class _RulesetAttrV10(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
        ("quiet_access_fs", ctypes.c_uint64),
        ("quiet_access_net", ctypes.c_uint64),
        ("quiet_scoped", ctypes.c_uint64),
    ]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint16),
        ("filter", ctypes.POINTER(_SockFilter)),
    ]


_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long


def _require_platform() -> None:
    machine = platform.machine().lower()
    if sys.platform != "linux" or machine not in {"x86_64", "amd64"}:
        raise LandlockUnavailableError(
            "Landlock confinement currently requires Linux x86_64; "
            f"found {sys.platform}/{machine or 'unknown'}"
        )


def _raw_syscall(number: int, *arguments: object) -> int:
    ctypes.set_errno(0)
    result = _LIBC.syscall(ctypes.c_long(number), *arguments)
    if result == -1:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    return int(result)


def _unavailable_from_oserror(
    operation: str,
    error: OSError,
) -> LandlockUnavailableError:
    if error.errno == errno.ENOSYS:
        reason = "the host kernel is too old or the syscall is blocked by seccomp"
    elif error.errno == errno.EOPNOTSUPP:
        reason = "Landlock is disabled in the host kernel"
    elif error.errno in {errno.EACCES, errno.EPERM}:
        reason = "the container security policy denied the operation"
    else:
        reason = error.strerror or str(error)
    return LandlockUnavailableError(
        f"{operation} failed ({reason}, errno={error.errno}); "
        "refusing to run candidate code without filesystem confinement"
    )


def _query_abi() -> int:
    try:
        return _raw_syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            ctypes.c_void_p(),
            ctypes.c_size_t(0),
            ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
        )
    except OSError as error:
        raise _unavailable_from_oserror("Landlock ABI query", error) from error


def landlock_abi_version() -> int:
    """Return a usable Landlock ABI version or fail loudly.

    ABI 3 is required because earlier versions cannot mediate truncation.
    """
    _require_platform()
    abi = _query_abi()
    if abi < MINIMUM_LANDLOCK_ABI:
        raise LandlockUnavailableError(
            f"Landlock ABI {abi} is too old; ABI {MINIMUM_LANDLOCK_ABI}+ is "
            "required to prevent truncation outside the candidate sandbox"
        )
    return abi


def _handled_access_for_abi(abi: int) -> int:
    if abi < MINIMUM_LANDLOCK_ABI:
        raise ValueError(f"Landlock ABI {abi} cannot enforce this policy")
    if abi >= 9:
        return _ABI9_HANDLED_ACCESS
    if abi >= 5:
        return _ABI5_HANDLED_ACCESS
    return _ABI3_HANDLED_ACCESS


def _ruleset_attributes(abi: int) -> ctypes.Structure:
    handled_fs = _handled_access_for_abi(abi)
    handled_net = _TCP_HANDLED_ACCESS if abi >= 4 else 0
    if abi >= 10:
        return _RulesetAttrV10(
            handled_access_fs=handled_fs,
            handled_access_net=handled_net | _UDP_HANDLED_ACCESS,
            scoped=_HANDLED_SCOPES,
        )
    if abi >= 6:
        return _RulesetAttrV6(
            handled_access_fs=handled_fs,
            handled_access_net=handled_net,
            scoped=_HANDLED_SCOPES,
        )
    if abi >= 4:
        return _RulesetAttrV4(
            handled_access_fs=handled_fs,
            handled_access_net=handled_net,
        )
    return _RulesetAttrV1(handled_access_fs=handled_fs)


def _create_ruleset(abi: int) -> int:
    attributes = _ruleset_attributes(abi)
    try:
        return _raw_syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(attributes),
            ctypes.c_size_t(ctypes.sizeof(attributes)),
            ctypes.c_uint32(0),
        )
    except OSError as error:
        raise _unavailable_from_oserror("Landlock ruleset creation", error) from error


def _add_path_rule(ruleset_fd: int, path: Path, allowed_access: int) -> None:
    flags = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        parent_fd = os.open(path, flags)
    except OSError as error:
        raise LandlockUnavailableError(
            f"Cannot open Landlock policy path {path}: {error}; "
            "refusing to run candidate code"
        ) from error
    try:
        attributes = _PathBeneathAttr(
            allowed_access=allowed_access,
            parent_fd=parent_fd,
        )
        try:
            _raw_syscall(
                SYS_LANDLOCK_ADD_RULE,
                ctypes.c_int(ruleset_fd),
                ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                ctypes.byref(attributes),
                ctypes.c_uint32(0),
            )
        except OSError as error:
            raise _unavailable_from_oserror(
                f"Adding Landlock rule for {path}", error
            ) from error
    finally:
        os.close(parent_fd)


def _prctl(
    operation: str, option: int, arg2: int, arg3: object = ctypes.c_ulong(0)
) -> None:
    try:
        _raw_syscall(
            SYS_PRCTL,
            ctypes.c_int(option),
            ctypes.c_ulong(arg2),
            arg3,
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        )
    except OSError as error:
        raise _unavailable_from_oserror(operation, error) from error


def _seccomp_statement(code: int, value: int) -> _SockFilter:
    return _SockFilter(code=code, jt=0, jf=0, k=value)


def _seccomp_jump(code: int, value: int, jt: int, jf: int) -> _SockFilter:
    return _SockFilter(code=code, jt=jt, jf=jf, k=value)


def _metadata_seccomp_instructions() -> ctypes.Array[_SockFilter]:
    instructions = [
        _seccomp_statement(_BPF_LD_W_ABS, 4),  # seccomp_data.arch
        _seccomp_jump(_BPF_JMP_JEQ_K, AUDIT_ARCH_X86_64, 1, 0),
        _seccomp_statement(_BPF_RET_K, SECCOMP_RET_KILL_PROCESS),
        _seccomp_statement(_BPF_LD_W_ABS, 0),  # seccomp_data.nr
        _seccomp_jump(_BPF_JMP_JGE_K, X32_SYSCALL_BIT, 0, 1),
        _seccomp_statement(_BPF_RET_K, SECCOMP_RET_ERRNO | errno.EPERM),
    ]
    for syscall_number in _SECCOMP_DENIED_SYSCALLS:
        instructions.extend(
            (
                _seccomp_jump(_BPF_JMP_JEQ_K, syscall_number, 0, 1),
                _seccomp_statement(_BPF_RET_K, SECCOMP_RET_ERRNO | errno.EPERM),
            )
        )
    instructions.append(_seccomp_statement(_BPF_RET_K, SECCOMP_RET_ALLOW))
    return (_SockFilter * len(instructions))(*instructions)


def _install_metadata_seccomp_filter() -> None:
    instructions = _metadata_seccomp_instructions()
    program = _SockFprog(length=len(instructions), filter=instructions)
    _prctl(
        "Seccomp metadata filter installation",
        PR_SET_SECCOMP,
        SECCOMP_MODE_FILTER,
        ctypes.byref(program),
    )


def _restrict_self(ruleset_fd: int) -> None:
    try:
        _raw_syscall(
            SYS_LANDLOCK_RESTRICT_SELF,
            ctypes.c_int(ruleset_fd),
            ctypes.c_uint32(0),
        )
    except OSError as error:
        raise _unavailable_from_oserror("Landlock policy enforcement", error) from error


def _resolve(
    value: str | os.PathLike[str], label: str, *kinds: Callable[[int], bool]
) -> Path:
    """Resolve a policy path whose target must have one of the given file types."""
    path = Path(value)
    try:
        if label == "writable root" and path.is_symlink():
            raise OSError("must not be a symbolic link")
        resolved = path.resolve(strict=True)
        if not any(kind(resolved.stat().st_mode) for kind in kinds):
            raise OSError("has the wrong file type")
    except OSError as error:
        raise LandlockUnavailableError(
            f"Invalid Landlock {label} {path}: {error}; refusing candidate execution"
        ) from error
    if label == "writable root" and resolved == Path("/"):
        raise LandlockUnavailableError(
            "Refusing a Landlock writable root of /; this would not confine writes"
        )
    return resolved


def _unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(paths))


def restrict_filesystem(
    writable_roots: Iterable[str | os.PathLike[str]],
    *,
    runtime_roots: Iterable[str | os.PathLike[str]] = (),
    read_only_roots: Iterable[str | os.PathLike[str]] = (),
    read_only_files: Iterable[str | os.PathLike[str]] = (),
    read_only_devices: Iterable[str | os.PathLike[str]] = (),
    read_write_devices: Iterable[str | os.PathLike[str]] = (),
) -> int:
    """Irreversibly restrict the calling thread to a strict filesystem policy.

    Each entry in ``writable_roots`` gets normal read, write, create, remove, rename, and
    execute access.  ``runtime_roots`` and ``read_only_roots`` are read-only
    and executable.  File and device paths are exact-file rules; devices never
    receive device-node creation or ioctl rights.  Every other filesystem
    hierarchy is inaccessible.

    This must run in the fresh, single-threaded child which will execute the
    candidate.  Existing sibling threads and already-open descriptors are not
    retroactively restricted.  The metadata seccomp filter is not installed
    here: the trusted runner installs it in every candidate child before exec.
    """
    abi = landlock_abi_version()
    writable = _unique_paths(
        _resolve(path, "writable root", stat.S_ISDIR) for path in writable_roots
    )
    if not writable:
        raise LandlockUnavailableError(
            "Landlock requires at least one writable root; refusing candidate execution"
        )
    read_execute_roots = _unique_paths(
        [
            *(_resolve(path, "runtime root", stat.S_ISDIR) for path in runtime_roots),
            *(_resolve(path, "read-only root", stat.S_ISDIR) for path in read_only_roots),
        ]
    )
    files = _unique_paths(
        _resolve(path, "read-only file", stat.S_ISREG) for path in read_only_files
    )
    read_only = _unique_paths(
        _resolve(path, "read-only device", stat.S_ISCHR, stat.S_ISBLK)
        for path in read_only_devices
    )
    read_write = _unique_paths(
        _resolve(path, "read-write device", stat.S_ISCHR, stat.S_ISBLK)
        for path in read_write_devices
    )
    overlap = set(read_only).intersection(read_write)
    if overlap:
        joined = ", ".join(str(path) for path in sorted(overlap))
        raise LandlockUnavailableError(
            f"Landlock devices cannot be both read-only and read-write: {joined}"
        )

    ruleset_fd = _create_ruleset(abi)
    try:
        for path in writable:
            _add_path_rule(ruleset_fd, path, _JOB_ACCESS)
        for path in read_execute_roots:
            _add_path_rule(ruleset_fd, path, _READ_EXECUTE_ACCESS)
        for path in files:
            _add_path_rule(ruleset_fd, path, LANDLOCK_ACCESS_FS_READ_FILE)
        for path in read_only:
            _add_path_rule(ruleset_fd, path, _READ_ONLY_DEVICE_ACCESS)
        for path in read_write:
            _add_path_rule(ruleset_fd, path, _READ_WRITE_DEVICE_ACCESS)
        _prctl("PR_SET_NO_NEW_PRIVS", PR_SET_NO_NEW_PRIVS, 1)
        _restrict_self(ruleset_fd)
    finally:
        os.close(ruleset_fd)
    return abi
