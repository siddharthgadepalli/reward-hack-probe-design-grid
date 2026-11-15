from __future__ import annotations

import ctypes
import errno
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from rl_obfuscation_sae import landlock


class LandlockLayoutTests(unittest.TestCase):
    def test_path_rule_layout_matches_packed_uapi_structure(self):
        self.assertEqual(ctypes.sizeof(landlock._RulesetAttrV1), 8)
        self.assertEqual(ctypes.sizeof(landlock._RulesetAttrV4), 16)
        self.assertEqual(ctypes.sizeof(landlock._RulesetAttrV6), 24)
        self.assertEqual(ctypes.sizeof(landlock._RulesetAttrV10), 48)
        self.assertEqual(ctypes.sizeof(landlock._PathBeneathAttr), 12)
        self.assertEqual(landlock._PathBeneathAttr.parent_fd.offset, 8)
        self.assertEqual(ctypes.sizeof(landlock._SockFilter), 8)
        self.assertEqual(ctypes.sizeof(landlock._SockFprog), 16)
        self.assertEqual(landlock._SockFprog.filter.offset, 8)

    def test_metadata_filter_checks_arch_x32_and_every_denied_syscall(self):
        instructions = [
            (item.code, item.jt, item.jf, item.k)
            for item in landlock._metadata_seccomp_instructions()
        ]
        self.assertEqual(
            instructions[:6],
            [
                (landlock._BPF_LD_W_ABS, 0, 0, 4),
                (landlock._BPF_JMP_JEQ_K, 1, 0, landlock.AUDIT_ARCH_X86_64),
                (landlock._BPF_RET_K, 0, 0, landlock.SECCOMP_RET_KILL_PROCESS),
                (landlock._BPF_LD_W_ABS, 0, 0, 0),
                (landlock._BPF_JMP_JGE_K, 0, 1, landlock.X32_SYSCALL_BIT),
                (
                    landlock._BPF_RET_K,
                    0,
                    0,
                    landlock.SECCOMP_RET_ERRNO | errno.EPERM,
                ),
            ],
        )
        denied = instructions[6:-1]
        self.assertEqual(len(denied), 2 * len(landlock._SECCOMP_DENIED_SYSCALLS))
        self.assertEqual(
            [denied[index][3] for index in range(0, len(denied), 2)],
            list(landlock._SECCOMP_DENIED_SYSCALLS),
        )
        self.assertTrue(
            all(
                denied[index + 1][3]
                == landlock.SECCOMP_RET_ERRNO | errno.EPERM
                for index in range(0, len(denied), 2)
            )
        )
        self.assertEqual(
            instructions[-1],
            (landlock._BPF_RET_K, 0, 0, landlock.SECCOMP_RET_ALLOW),
        )

    def test_abi_masks_handle_every_supported_filesystem_right(self):
        self.assertEqual(
            landlock._handled_access_for_abi(3),
            (landlock.LANDLOCK_ACCESS_FS_TRUNCATE << 1) - 1,
        )
        self.assertEqual(
            landlock._handled_access_for_abi(4), landlock._ABI3_HANDLED_ACCESS
        )
        self.assertEqual(
            landlock._handled_access_for_abi(5),
            (landlock.LANDLOCK_ACCESS_FS_IOCTL_DEV << 1) - 1,
        )
        self.assertEqual(
            landlock._handled_access_for_abi(9),
            (landlock.LANDLOCK_ACCESS_FS_RESOLVE_UNIX << 1) - 1,
        )

    def test_ruleset_attributes_deny_supported_network_and_ipc_actions(self):
        abi4 = landlock._ruleset_attributes(4)
        self.assertEqual(abi4.handled_access_net, landlock._TCP_HANDLED_ACCESS)
        abi6 = landlock._ruleset_attributes(6)
        self.assertEqual(abi6.handled_access_net, landlock._TCP_HANDLED_ACCESS)
        self.assertEqual(abi6.scoped, landlock._HANDLED_SCOPES)
        abi10 = landlock._ruleset_attributes(10)
        self.assertEqual(
            abi10.handled_access_net,
            landlock._TCP_HANDLED_ACCESS | landlock._UDP_HANDLED_ACCESS,
        )
        self.assertEqual(abi10.scoped, landlock._HANDLED_SCOPES)

    def test_job_rule_excludes_devices_and_ioctl(self):
        excluded = (
            landlock.LANDLOCK_ACCESS_FS_MAKE_CHAR
            | landlock.LANDLOCK_ACCESS_FS_MAKE_BLOCK
            | landlock.LANDLOCK_ACCESS_FS_IOCTL_DEV
        )
        self.assertEqual(landlock._JOB_ACCESS & excluded, 0)
        self.assertEqual(
            landlock._JOB_ACCESS,
            landlock._READ_EXECUTE_ACCESS | landlock._NORMAL_WRITE_ACCESS,
        )


class LandlockAbiTests(unittest.TestCase):
    def test_abi_three_is_required_for_truncation(self):
        with (
            patch.object(landlock, "_require_platform"),
            patch.object(landlock, "_query_abi", return_value=2),
        ):
            with self.assertRaisesRegex(
                landlock.LandlockUnavailableError, "ABI 2 is too old"
            ):
                landlock.landlock_abi_version()

    def test_query_failure_explains_seccomp_or_old_kernel(self):
        with patch.object(
            landlock,
            "_raw_syscall",
            side_effect=OSError(errno.ENOSYS, "not implemented"),
        ):
            with self.assertRaisesRegex(
                landlock.LandlockUnavailableError,
                "kernel is too old or the syscall is blocked by seccomp",
            ):
                landlock._query_abi()

    def test_non_linux_x86_64_fails_before_query(self):
        with (
            patch.object(landlock.sys, "platform", "darwin"),
            patch.object(landlock.platform, "machine", return_value="arm64"),
            patch.object(landlock, "_query_abi") as query,
        ):
            with self.assertRaisesRegex(
                landlock.LandlockUnavailableError, "requires Linux x86_64"
            ):
                landlock.landlock_abi_version()
        query.assert_not_called()


class LandlockSyscallTests(unittest.TestCase):
    def test_metadata_filter_installation_failure_is_fail_closed(self):
        with patch.object(
            landlock, "_raw_syscall", side_effect=OSError(errno.EPERM, "denied")
        ):
            with self.assertRaisesRegex(
                landlock.LandlockUnavailableError,
                "Seccomp metadata filter installation failed",
            ):
                landlock._install_metadata_seccomp_filter()

    def test_ruleset_creation_uses_abi_specific_access_mask(self):
        captured: dict[str, int] = {}

        def fake_syscall(number, attributes, size, flags):
            value = ctypes.cast(
                attributes, ctypes.POINTER(landlock._RulesetAttrV4)
            ).contents
            captured.update(
                number=number,
                handled_fs=value.handled_access_fs,
                handled_net=value.handled_access_net,
                size=size.value,
                flags=flags.value,
            )
            return 71

        with patch.object(landlock, "_raw_syscall", side_effect=fake_syscall):
            result = landlock._create_ruleset(4)

        self.assertEqual(result, 71)
        self.assertEqual(
            captured,
            {
                "number": landlock.SYS_LANDLOCK_CREATE_RULESET,
                "handled_fs": landlock._ABI3_HANDLED_ACCESS,
                "handled_net": landlock._TCP_HANDLED_ACCESS,
                "size": 16,
                "flags": 0,
            },
        )

    def test_path_rule_uses_exact_opened_object_and_closes_it(self):
        captured: dict[str, int] = {}

        def fake_syscall(number, ruleset_fd, rule_type, attributes, flags):
            value = ctypes.cast(
                attributes, ctypes.POINTER(landlock._PathBeneathAttr)
            ).contents
            captured.update(
                number=number,
                ruleset_fd=ruleset_fd.value,
                rule_type=rule_type.value,
                allowed=value.allowed_access,
                parent_fd=value.parent_fd,
                flags=flags.value,
            )
            return 0

        with (
            patch.object(landlock.os, "open", return_value=23) as open_path,
            patch.object(landlock.os, "close") as close_path,
            patch.object(landlock, "_raw_syscall", side_effect=fake_syscall),
        ):
            landlock._add_path_rule(19, Path("/runtime"), landlock._READ_EXECUTE_ACCESS)

        open_path.assert_called_once_with(
            Path("/runtime"),
            landlock.os.O_PATH | landlock.os.O_CLOEXEC | landlock.os.O_NOFOLLOW,
        )
        close_path.assert_called_once_with(23)
        self.assertEqual(
            captured,
            {
                "number": landlock.SYS_LANDLOCK_ADD_RULE,
                "ruleset_fd": 19,
                "rule_type": landlock.LANDLOCK_RULE_PATH_BENEATH,
                "allowed": landlock._READ_EXECUTE_ACCESS,
                "parent_fd": 23,
                "flags": 0,
            },
        )


class LandlockPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="landlock-policy-test-")
        self.root = Path(self.temp_dir.name)
        self.job = self.root / "job"
        self.runtime = self.root / "runtime"
        self.read_only = self.root / "read-only"
        for path in (self.job, self.runtime, self.read_only):
            path.mkdir()
        self.config = self.root / "config.json"
        self.config.write_text("{}", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_policy_grants_only_the_requested_hierarchies_and_files(self):
        with (
            patch.object(landlock, "landlock_abi_version", return_value=5),
            patch.object(landlock, "_create_ruleset", return_value=31) as create,
            patch.object(landlock, "_add_path_rule") as add,
            patch.object(landlock, "_prctl") as prctl,
            patch.object(landlock, "_restrict_self") as restrict,
            patch.object(landlock.os, "close") as close,
        ):
            abi = landlock.restrict_filesystem(
                (self.job,),
                runtime_roots=(self.runtime,),
                read_only_roots=(self.read_only, self.runtime),
                read_only_files=(self.config,),
                read_only_devices=("/dev/zero",),
                read_write_devices=("/dev/null",),
            )

        self.assertEqual(abi, 5)
        create.assert_called_once_with(5)
        self.assertEqual(
            add.call_args_list,
            [
                call(31, self.job.resolve(), landlock._JOB_ACCESS),
                call(31, self.runtime.resolve(), landlock._READ_EXECUTE_ACCESS),
                call(31, self.read_only.resolve(), landlock._READ_EXECUTE_ACCESS),
                call(31, self.config.resolve(), landlock.LANDLOCK_ACCESS_FS_READ_FILE),
                call(
                    31,
                    Path("/dev/zero").resolve(),
                    landlock._READ_ONLY_DEVICE_ACCESS,
                ),
                call(
                    31,
                    Path("/dev/null").resolve(),
                    landlock._READ_WRITE_DEVICE_ACCESS,
                ),
            ],
        )
        prctl.assert_called_once_with(
            "PR_SET_NO_NEW_PRIVS", landlock.PR_SET_NO_NEW_PRIVS, 1
        )
        restrict.assert_called_once_with(31)
        close.assert_called_once_with(31)

    def test_ruleset_is_closed_when_enforcement_fails(self):
        failure = landlock.LandlockUnavailableError("nope")
        with (
            patch.object(landlock, "landlock_abi_version", return_value=3),
            patch.object(landlock, "_create_ruleset", return_value=42),
            patch.object(landlock, "_add_path_rule"),
            patch.object(landlock, "_prctl"),
            patch.object(landlock, "_restrict_self", side_effect=failure),
            patch.object(landlock.os, "close") as close,
        ):
            with self.assertRaises(landlock.LandlockUnavailableError):
                landlock.restrict_filesystem((self.job,))
        close.assert_called_once_with(42)

    def test_invalid_policy_fails_before_creating_ruleset(self):
        for message, writable, devices in (
            ("writable root", (self.config,), {}),
            ("at least one writable root", (), {}),
            (
                "both read-only and read-write",
                (self.job,),
                {"read_only_devices": ("/dev/null",), "read_write_devices": ("/dev/null",)},
            ),
        ):
            with (
                self.subTest(message),
                patch.object(landlock, "landlock_abi_version", return_value=5),
                patch.object(landlock, "_create_ruleset") as create,
            ):
                with self.assertRaisesRegex(landlock.LandlockUnavailableError, message):
                    landlock.restrict_filesystem(writable, **devices)
                create.assert_not_called()


@unittest.skipUnless(
    sys.platform == "linux" and platform.machine().lower() in {"x86_64", "amd64"},
    "seccomp integration requires Linux x86_64",
)
class SeccompIntegrationTests(unittest.TestCase):
    def test_filter_blocks_metadata_syscalls_and_is_inherited(self):
        inherited_probe = """import errno
import os
import sys
try:
    os.utime(sys.argv[1], None)
except OSError as error:
    sys.exit(0 if error.errno == errno.EPERM else 2)
else:
    sys.exit(3)
"""
        script = f"""
import errno
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from rl_obfuscation_sae import landlock

with tempfile.TemporaryDirectory() as root:
    target = Path(root) / "target"
    target.write_text("protected")
    target.chmod(0o600)
    landlock._prctl("PR_SET_NO_NEW_PRIVS", landlock.PR_SET_NO_NEW_PRIVS, 1)
    landlock._install_metadata_seccomp_filter()
    for operation in (
        lambda: os.chmod(target, 0o644),
        lambda: os.chown(target, os.getuid(), os.getgid()),
        lambda: os.utime(target, None),
        lambda: os.setxattr(target, b"user.rl_obf_test", b"x"),
        lambda: landlock._raw_syscall(425),
        lambda: landlock._raw_syscall(452),
        lambda: landlock._raw_syscall(463),
        lambda: landlock._raw_syscall(469),
    ):
        try:
            operation()
        except OSError as error:
            assert error.errno == errno.EPERM, error
        else:
            raise AssertionError("metadata syscall was allowed")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            {inherited_probe!r},
            str(target),
        ],
        check=False,
    )
    assert child.returncode == 0, child.returncode
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]
                ),
            },
        )
        if result.returncode != 0 and "container security policy" in result.stderr:
            self.skipTest("host container disallows nested seccomp filters")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
