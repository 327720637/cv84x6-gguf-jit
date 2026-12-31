"""Exercise G7 failure modes without a board or elevated privileges."""

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SMOKE = TOOLS / "release_evb_smoke.sh"
sys.path.insert(0, str(TOOLS))
from check_ggml_stats import check  # noqa: E402


class SmokeTests(unittest.TestCase):
    def rejected(self, script, *args, env=None):
        result = subprocess.run(["bash", script, *args], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=20, check=False, env=env)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertNotIn("PASSED", result.stdout)
        return result.stdout

    def _install_isolated_ps(self, fake_bin: Path, root_pid: int) -> Path:
        """Install a fixture-scoped `ps` wrapper that only reports processes
        within `root_pid`'s process subtree so concurrent host tests never
        cause false positives."""
        real_ps = shutil.which("ps")
        self.assertIsNotNone(real_ps, "ps command must be available on host")
        ps_wrapper = fake_bin / "ps"
        ps_wrapper.write_text(
            f"#!{sys.executable}\n"
            "import subprocess\n"
            f"ROOT_PID = {root_pid}\n"
            f"REAL_PS = {real_ps!r}\n"
            "out = subprocess.check_output([REAL_PS, '-eo', 'pid=,ppid=,comm='], text=True)\n"
            "rows = []\n"
            "ppid_map = {}\n"
            "for line in out.splitlines():\n"
            "    parts = line.split(None, 2)\n"
            "    if len(parts) < 3:\n"
            "        continue\n"
            "    p, pp, c = int(parts[0]), int(parts[1]), parts[2].strip()\n"
            "    ppid_map[p] = pp\n"
            "    rows.append((p, pp, c))\n"
            "def in_subtree(pid):\n"
            "    cur = pid\n"
            "    for _ in range(64):\n"
            "        if cur == ROOT_PID:\n"
            "            return True\n"
            "        nxt = ppid_map.get(cur)\n"
            "        if not nxt or nxt == cur or nxt <= 1:\n"
            "            return False\n"
            "        cur = nxt\n"
            "    return False\n"
            "for p, pp, c in rows:\n"
            "    if in_subtree(p):\n"
            "        print(f'{p} {pp} {c}')\n"
        )
        ps_wrapper.chmod(0o700)
        return ps_wrapper

    def _prepare_smoke_fixture(self, work: Path, stats_line: str, poison_line_file: Path,
                               llama_cli_extra: str = ""):
        shutil.copy2(TOOLS / "check_ggml_stats.py", work / "check_ggml_stats.py")
        script = work / SMOKE.name
        mbox = work / "mbox"
        ion = work / "ion"
        model = work / "dummy.gguf"
        fake_bin = work / "bin"
        fake_bin.mkdir(exist_ok=True)

        mbox.write_text("mbox: started=1 degraded=0 fails=0\n")
        ion.write_text("npu heap size:100 bytes, used:0 bytes\n")
        model.write_bytes(b"GGUF")

        self._install_isolated_ps(fake_bin, os.getpid())

        llama_cli = fake_bin / "llama-cli"
        llama_cli.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'printf "%s\\n" "{stats_line}" >&2\n'
            'if [[ -n "${CV84X6_POISON_ION_MIB:-}" ]]; then\n'
            f'    cat "{poison_line_file}" >&2\n'
            "fi\n"
            f"{llama_cli_extra}\n"
            'printf "deterministic answer\\n"\n'
        )
        llama_cli.chmod(0o700)

        llama_ppl = fake_bin / "llama-perplexity"
        llama_ppl.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'printf "%s\\n" "{stats_line}"\n'
            'printf "Final estimate: PPL = 10.50\\n"\n'
        )
        llama_ppl.chmod(0o700)

        llama_bench = fake_bin / "llama-bench"
        llama_bench.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'printf "%s\\n" "{stats_line}"\n'
            'printf "| dummy | pp512 | 120.00 ± 0.00 |\\n"\n'
            'printf "| dummy | tg128 | 25.00 ± 0.00 |\\n"\n'
        )
        llama_bench.chmod(0o700)

        llama_batched = fake_bin / "llama-batched-bench"
        llama_batched.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'printf "%s\\n" "{stats_line}"\n'
            'printf "| 128 | 32 | 8 | 1 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 |\\n"\n'
        )
        llama_batched.chmod(0o700)

        source = SMOKE.read_text().replace("/dev/bm-tpu* /dev/bm-sophon*", "/dev/null")
        source = source.replace("run_sudo cat /proc/bmtpu/mbox_info", f'cat "{mbox}"')
        source = source.replace(
            "run_sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary",
            f'cat "{ion}"',
        )
        source = source.replace(
            'PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"',
            f'PATH="{fake_bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"',
        )
        source = source.replace(
            'bash -lc "set -euo pipefail; ${cmd}"',
            'bash -c "set -euo pipefail; ${cmd}"',
        )
        script.write_text(source)

        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
        return script, model, fake_bin, env

    def test_required_gates(self):
        self.assertIn("--fuzz-bin required", self.rejected(SMOKE))
        self.assertIn("no executable gates", self.rejected(SMOKE, "--allow-skip-g7a"))
        self.assertIn("no executable gates", self.rejected(
            SMOKE, "--allow-skip-g7a", "--deb-dir", ".", "--skip-deb-lifecycle"))
        self.rejected(SMOKE, "--mode", "invalid", "--fuzz-bin", "/bin/true")
        for flag, value in (("--iters", "0"), ("--poison-mib", "4294967296"), ("--seed", "18446744073709551616")):
            self.rejected(SMOKE, "--fuzz-bin", "/bin/true", flag, value)
        if not any(p.is_char_device() for pattern in ("bm-tpu*", "bm-sophon*")
                   for p in Path("/dev").glob(pattern)):
            self.assertIn("device node", self.rejected(SMOKE, "--fuzz-bin", "/bin/true"))

    def test_missing_telemetry_or_no_work(self):
        # Redirect only this temporary copy. Never allow overriding the device
        # or kernel counters in the actual release script.
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            script = work / SMOKE.name
            mbox = work / "mbox"
            ion = work / "ion"
            source = SMOKE.read_text().replace("/dev/bm-tpu* /dev/bm-sophon*", "/dev/null")
            source = source.replace("run_sudo cat /proc/bmtpu/mbox_info", f'cat "{mbox}"')
            source = source.replace("run_sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary",
                                    f'cat "{ion}"')
            script.write_text(source)
            args = ("--fuzz-bin", "/bin/true", "--work-dir", work)
            self.assertIn("cannot read mailbox", self.rejected(script, *args))
            mbox.write_text("mbox: degraded=0 fails=unknown\n")
            self.assertIn("malformed", self.rejected(script, *args))
            for fields in ("started=0 degraded=0 fails=0", "started=1 degraded=1 fails=0",
                           "started=1 degraded=0 fails=0 fails=unknown"):
                mbox.write_text(f"mbox: {fields}\n")
                self.assertIn("malformed", self.rejected(script, *args))
            mbox.write_text("mbox: started=1 degraded=0 fails=0\n")
            self.assertIn("cannot read ION", self.rejected(script, *args))
            ion.write_text("npu heap size:100 bytes, used:? bytes\n")
            self.assertIn("malformed", self.rejected(script, *args))
            ion.write_text("npu heap size:100 bytes, used:0 bytes\n")
            self.assertIn("fuzz summary", self.rejected(script, *args))
            # A stub can return success and print a plausible summary while
            # ignoring the requested workload and poison parameters.
            stub = work / "empty-fuzz"
            stub.write_text("#!/bin/sh\necho '=== [G7-A] PASS (1/1 cases, 0 NaN/Inf, 0 ION leak, 0s) ==='\n")
            stub.chmod(0o700)
            self.assertIn("inconsistent fuzz", self.rejected(script, "--fuzz-bin", stub, "--work-dir", work))

    def test_single_deb_discovery_and_checksum_validation(self):
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            script = work / SMOKE.name
            mbox = work / "mbox"
            ion = work / "ion"
            mbox.write_text("mbox: started=1 degraded=0 fails=0\n")
            ion.write_text("npu heap size:100 bytes, used:0 bytes\n")
            source = SMOKE.read_text().replace("/dev/bm-tpu* /dev/bm-sophon*", "/dev/null")
            source = source.replace("run_sudo cat /proc/bmtpu/mbox_info", f'cat "{mbox}"')
            source = source.replace("run_sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary",
                                    f'cat "{ion}"')
            script.write_text(source)

            deb_dir = work / "debs"
            deb_dir.mkdir()
            # Legacy dual-deb names must not satisfy unified single-deb discovery.
            (deb_dir / "cv84x6-llama-cpp_1.0.0_arm64.deb").write_bytes(b"legacy1")
            (deb_dir / "libggml-cv84x6_1.0.0_arm64.deb").write_bytes(b"legacy2")
            self.assertIn(
                "expected one cv84x6-gguf-jit_*_arm64.deb candidate",
                self.rejected(script, "--allow-skip-g7a", "--deb-dir", deb_dir, "--work-dir", work),
            )

            # Single candidate without SHA256SUMS must fail.
            cand = deb_dir / "cv84x6-gguf-jit_1.0.0_arm64.deb"
            cand.write_bytes(b"unified-deb-placeholder")
            self.assertIn(
                "missing SHA256SUMS",
                self.rejected(script, "--allow-skip-g7a", "--deb-dir", deb_dir, "--work-dir", work),
            )

            # SHA256SUMS present but omitting the unified candidate must fail.
            other = deb_dir / "other.bin"
            other.write_bytes(b"other")
            other_sha = subprocess.check_output(["sha256sum", other.name], cwd=deb_dir, text=True)
            (deb_dir / "SHA256SUMS").write_text(other_sha)
            self.assertIn(
                "candidate missing from SHA256SUMS",
                self.rejected(script, "--allow-skip-g7a", "--deb-dir", deb_dir, "--work-dir", work),
            )

            # Confirm three-suite probe and unified install/purge paths are wired.
            text = SMOKE.read_text()
            for expected in (
                "/opt/sophon/cv84x6-gguf-jit",
                "libexec/llama/lib/libggml-cv84x6.so",
                "libexec/sd/lib/libggml-cv84x6.so",
                "whisper-cli --help",
                "sd-cli --help",
                "apt-get purge -y cv84x6-gguf-jit",
            ):
                self.assertIn(expected, text)

    def test_stats(self):
        record = ("[cv84x6-ggml-stats] graphs=1 llm_fused=1 mtp_fused=0 vit_fused=0 "
                  "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=2 multi_fullnet=1")
        self.assertEqual(check("npu", [record])["cpu_fallback_ops"], 2)
        for malformed in ([], [record.replace("fallback=0", "")],
                          [record.replace("fallback=0", "fallback=1"), record],
                          [record.replace("fallback=0", "fallback=?")],
                          [record + " fallback=0"],
                          [record.replace("multi_fullnet=1", "multi_fullnet=0")],
                          [record.replace("host_mock_matched=0", "host_mock_matched=1")],
                          [record.replace("cpu_fallback_ops=2", "")],
                          [record.replace("mode=npu", "mode=host_mock")]):
            with self.assertRaises(ValueError):
                check("npu", malformed)
        host = record.replace("mode=npu", "mode=host_mock").replace("multi_fullnet=1", "multi_fullnet=0")
        host = host.replace("llm_fused=1", "llm_fused=0").replace("host_mock_matched=0", "host_mock_matched=1")
        self.assertEqual(check("host_mock", [host])["host_mock_matched"], 1)
        with self.assertRaises(ValueError):
            check("host_mock", [host.replace("llm_fused=0", "llm_fused=1")])

    def test_ion_poison_log_matching(self):
        stats_line = (
            "[cv84x6-ggml-stats] graphs=1 llm_fused=1 mtp_fused=0 vit_fused=0 "
            "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=0 multi_fullnet=1"
        )
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            poison_line_file = work / "poison_line.txt"
            script, model, _, env = self._prepare_smoke_fixture(work, stats_line, poison_line_file)

            common_args = (
                "--allow-skip-g7a",
                "--skip-deb-lifecycle",
                "--poison-mib", "1024",
                "--model-hybrid", str(model),
                "--work-dir", str(work),
            )

            # Multi-device format (dev=0 and multi-digit dev) and legacy single-device format must pass.
            for line in (
                "[cv84x6-ggml] poisoned and released 1024 MiB ION on dev=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 1024 MiB ION on dev=12 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 1024 MiB ION with 0x7FFF7FFF\n",
            ):
                poison_line_file.write_text(line)
                result = subprocess.run(
                    ["bash", script, *common_args],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=20,
                    check=False,
                    env=env,
                )
                self.assertEqual(result.returncode, 0, f"expected PASS for {line!r}, got:\n{result.stdout}")
                self.assertIn("ALL RELEASE EVB SMOKE GATES PASSED", result.stdout)

            # Missing evidence, mismatched poison size, or malformed device tag must fail.
            for bad_line in (
                "",
                "[cv84x6-ggml] poisoned and released 512 MiB ION on dev=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 10240 MiB ION on dev=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 1024 MiB ION on dev=abc with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 1024 MiB ION on dev=0 with 0x00000000\n",
            ):
                poison_line_file.write_text(bad_line)
                out = self.rejected(script, *common_args, env=env)
                self.assertIn("no evidence of ION poisoning", out)

    def test_process_snapshot_isolation(self):
        """Pre-existing concurrent llama-cli must not false-positive, while a
        leaked llama-cli spawned by this smoke run must still fail the gate."""
        stats_line = (
            "[cv84x6-ggml-stats] graphs=1 llm_fused=1 mtp_fused=0 vit_fused=0 "
            "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=0 multi_fullnet=1"
        )
        # Ensure reparented orphans spawned by the test stay under this test
        # process so the isolated `ps` wrapper always observes them.
        PR_SET_CHILD_SUBREAPER = 36
        try:
            ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
        except Exception:
            pass

        sleep_bin = shutil.which("sleep")
        self.assertIsNotNone(sleep_bin, "sleep binary must exist")

        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            poison_line_file = work / "poison_line.txt"
            poison_line_file.write_text(
                "[cv84x6-ggml] poisoned and released 1024 MiB ION on dev=0 with 0x7FFF7FFF\n"
            )
            # Create a real executable named `llama-cli` (Linux comm == "llama-cli")
            # backed by `sleep` so both pre-existing and leaked process scenarios
            # exercise real kernel /proc/<pid>/comm and /proc/<pid>/stat.
            dummy_dir = work / "dummy_proc"
            dummy_dir.mkdir()
            dummy_llama = dummy_dir / "llama-cli"
            shutil.copy2(sleep_bin, dummy_llama)
            dummy_llama.chmod(0o700)

            script, model, _, env = self._prepare_smoke_fixture(work, stats_line, poison_line_file)
            common_args = (
                "--allow-skip-g7a",
                "--skip-deb-lifecycle",
                "--poison-mib", "1024",
                "--model-hybrid", str(model),
                "--work-dir", str(work),
            )

            # 1. External pre-existing concurrent `llama-cli` must NOT trigger false positive.
            ext_proc = subprocess.Popen(
                [str(dummy_llama), "30"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                res = subprocess.run(
                    ["bash", script, *common_args],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=20,
                    check=False,
                    env=env,
                )
                self.assertEqual(res.returncode, 0, f"pre-existing llama-cli caused false positive:\n{res.stdout}")
                self.assertIn("leftover_procs  = none", res.stdout)
                self.assertIn("ALL RELEASE EVB SMOKE GATES PASSED", res.stdout)
            finally:
                ext_proc.terminate()
                try:
                    ext_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    ext_proc.kill()
                    ext_proc.wait(timeout=5)

            # 2. A real `llama-cli` leaked during this smoke run MUST be caught.
            leak_pid_file = work / "leaked_llama.pid"
            leak_snippet = (
                f'if [[ ! -f "{leak_pid_file}" ]]; then\n'
                f'    "{dummy_llama}" 30 >/dev/null 2>&1 &\n'
                f'    echo $! > "{leak_pid_file}"\n'
                "fi"
            )
            script2, model2, _, env2 = self._prepare_smoke_fixture(
                work, stats_line, poison_line_file, llama_cli_extra=leak_snippet
            )
            try:
                out = self.rejected(
                    script2,
                    "--allow-skip-g7a",
                    "--skip-deb-lifecycle",
                    "--poison-mib", "1024",
                    "--model-hybrid", str(model2),
                    "--work-dir", str(work),
                    env=env2,
                )
                self.assertIn("test processes still running", out)
                self.assertIn("llama-cli", out)
            finally:
                if leak_pid_file.exists():
                    try:
                        leaked_pid = int(leak_pid_file.read_text().strip())
                        os.kill(leaked_pid, signal.SIGKILL)
                        os.waitpid(leaked_pid, 0)
                    except (ValueError, ProcessLookupError, ChildProcessError):
                        pass


if __name__ == "__main__":
    unittest.main()
