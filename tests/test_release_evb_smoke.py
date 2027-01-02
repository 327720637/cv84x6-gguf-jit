"""Exercise G7 failure modes without a board or elevated privileges."""

import base64
import ctypes
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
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

        dmesg_bin = fake_bin / "dmesg"
        dmesg_bin.write_text("#!/usr/bin/env bash\nexit 0\n")
        dmesg_bin.chmod(0o700)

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
        source = source.replace("run_sudo dmesg", f'"{fake_bin}/dmesg"')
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
                "--allow-partial",
                "--skip-deb-lifecycle",
                "--poison-mib", "1024",
                "--model-hybrid", str(model),
                "--work-dir", str(work),
            )

            # Real production format (initialized BareRuntime + exact integer bytes + dev + heap, multi-heap) must pass.
            valid_two_heap = (
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml]   ION heap 1: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n"
            )
            for line in (
                valid_two_heap,
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n",
                "[cv84x6-ggml] initialized BareRuntime dev=12 mode=PCIe EP mmap=0 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=12 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml]   ION heap 1: avail=64.0 MiB / total=64.0 MiB avail_bytes=67108864 total_bytes=67108864\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml]   ION heap 1: avail=32.0 MiB / total=64.0 MiB\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n",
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
                self.assertIn("PARTIAL DIAGNOSTIC EVB SMOKE COMPLETED (PARTIAL_PASS)", result.stdout)
                self.assertIn("inference_gates = 1 (G7-B:hybrid)", result.stdout)

            # Without --allow-partial, PARTIAL_PASS must exit non-zero in formal release mode.
            poison_line_file.write_text(valid_two_heap)
            formal_args = tuple(a for a in common_args if a != "--allow-partial")
            out_formal = self.rejected(script, *formal_args, env=env)
            self.assertIn("incomplete release acceptance (PARTIAL_PASS)", out_formal)

            # Missing evidence, insufficient capacity (including 1023.9 MiB), wrong fill value,
            # missing dev/heap ids, missing BareRuntime init log, missing heap avail+poison,
            # or uninitialized device must fail.
            for bad_line in (
                "",
                "[cv84x6-ggml] poisoned and released 1024 MiB ION with 0x7FFF7FFF\n",
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 512.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 1023.9 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 10240.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=abc heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=xyz with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x00000000\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB\n"
                "[cv84x6-ggml]   ION heap 1: avail=12288.0 MiB / total=12288.0 MiB\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n",
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=2 heap=1 with 0x7FFF7FFF\n",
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
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n"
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
                "--allow-partial",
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
                self.assertIn("PARTIAL DIAGNOSTIC EVB SMOKE COMPLETED (PARTIAL_PASS)", res.stdout)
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

    @staticmethod
    def _extract_heredoc(tag: str) -> str:
        text = SMOKE.read_text(encoding="utf-8")
        m = re.search(rf"<<'{re.escape(tag)}'\n(.*?)\n{re.escape(tag)}\b", text, re.S)
        if not m:
            raise AssertionError(f"heredoc {tag!r} not found in {SMOKE}")
        return m.group(1)

    @staticmethod
    def _write_minimal_gguf(path: Path, arch: str, extra_str_kv=None):
        """Write a minimal GGUF v3 header containing general.architecture + optional string KV."""
        kvs = [("general.architecture", arch)]
        if extra_str_kv:
            kvs.extend(extra_str_kv)
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 0, len(kvs))
        for k, v in kvs:
            kb = k.encode("utf-8")
            vb = v.encode("utf-8")
            buf += struct.pack("<Q", len(kb)) + kb
            buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
            buf += struct.pack("<Q", len(vb)) + vb
        path.write_bytes(bytes(buf))

    @staticmethod
    def _write_png(path: Path, width: int, height: int, rgb_fn):
        def chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )
        rows = bytearray()
        for y in range(height):
            rows.append(0)  # filter type 0
            for x in range(width):
                r, g, b = rgb_fn(x, y)
                rows.extend((r & 0xFF, g & 0xFF, b & 0xFF))
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
        path.write_bytes(png)

    def test_embedding_array_parser_and_truncation_rejection(self):
        py_emb = self._extract_heredoc("PY_EMB")
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            # Valid 64-dim JSON array with cos(0,1) > cos(0,2)
            v0 = [1.0, 0.2] + [0.05] * 62
            v1 = [0.95, 0.25] + [0.05] * 62
            v2 = [-0.5, 0.9] + [0.01] * 62
            good_out = work / "array.out"
            good_out.write_text(json.dumps([v0, v1, v2]))
            res = subprocess.run([sys.executable, "-c", py_emb, str(good_out)],
                                 capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            info = json.loads(res.stdout.strip())
            self.assertEqual(info["dim"], 64)
            self.assertGreater(info["cos_pos"], info["cos_neg"])

            # Truncated default text output (16 dims) must be rejected.
            bad_trunc = work / "trunc.out"
            bad_trunc.write_text("embedding 0: " + " ".join(["0.1"] * 16) + " ...\n")
            res_bad = subprocess.run([sys.executable, "-c", py_emb, str(bad_trunc)],
                                     capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_bad.returncode, 0)

            # Inverted semantic ranking (cos_pos <= cos_neg) must be rejected.
            bad_rank = work / "bad_rank.out"
            bad_rank.write_text(json.dumps([v0, v2, v1]))
            res_rank = subprocess.run([sys.executable, "-c", py_emb, str(bad_rank)],
                                      capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_rank.returncode, 0)

    def test_empty_model_dir_and_all_suites_coverage_floor(self):
        stats_line = (
            "[cv84x6-ggml-stats] graphs=1 llm_fused=1 mtp_fused=0 vit_fused=0 "
            "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=0 multi_fullnet=1"
        )
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            poison_line_file = work / "poison.txt"
            poison_line_file.write_text(
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF\n"
            )
            script, _, _, env = self._prepare_smoke_fixture(work, stats_line, poison_line_file)
            empty_dir = work / "empty_models"
            empty_dir.mkdir()
            for extra in ([], ["--all-suites"]):
                out = self.rejected(
                    script, "--allow-skip-g7a", "--skip-deb-lifecycle",
                    "--model-dir", str(empty_dir), "--work-dir", str(work), *extra, env=env
                )
                self.assertNotIn("PASSED", out)

    def test_auto_discovery_role_exclusivity_mmproj_and_ambiguity(self):
        py_disc = self._extract_heredoc("PY_DISC")
        with tempfile.TemporaryDirectory(dir=".") as root:
            models = Path(root).resolve() / "models"
            (models / "vlm").mkdir(parents=True)
            (models / "ocr").mkdir(parents=True)
            # SD model must NOT be picked as LLM; plain VLM must NOT be picked as Omni;
            # PaddleOCR must pair with paddleocr-mmproj.gguf, not aa-mmproj.gguf.
            self._write_minimal_gguf(models / "sd-1.5.gguf", "sd1")
            self._write_minimal_gguf(models / "vlm" / "model.gguf", "qwen2vl")
            self._write_minimal_gguf(models / "vlm" / "mmproj.gguf", "clip")
            self._write_minimal_gguf(models / "ocr" / "aa-mmproj.gguf", "clip")
            self._write_minimal_gguf(models / "ocr" / "paddleocr.gguf", "paddleocr_vl")
            self._write_minimal_gguf(models / "ocr" / "paddleocr-mmproj.gguf", "clip")

            res = subprocess.run([sys.executable, "-c", py_disc, str(models), "1"],
                                 capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            found = json.loads(res.stdout.strip())
            self.assertEqual(found["model_llm"], "")
            self.assertEqual(found["model_omni_dir"], "")
            self.assertTrue(found["model_sd"].endswith("sd-1.5.gguf"), found)
            self.assertTrue(found["model_ocr"].endswith("paddleocr.gguf"), found)
            self.assertTrue(found["mmproj_ocr"].endswith("paddleocr-mmproj.gguf"), found)

            # Ambiguous second LLM candidate must be flagged by PY_DISC and rejected by PY_SH in live mode.
            self._write_minimal_gguf(models / "llama-a.gguf", "llama")
            self._write_minimal_gguf(models / "llama-b.gguf", "qwen2")
            res_amb = subprocess.run([sys.executable, "-c", py_disc, str(models), "0"],
                                     capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_amb.returncode, 0, res_amb.stderr + res_amb.stdout)
            amb_data = json.loads(res_amb.stdout.strip())
            self.assertIn("ambiguities", amb_data)
            self.assertIn("model_llm", amb_data["ambiguities"])
            py_sh = self._extract_heredoc("PY_SH")
            res_sh = subprocess.run([sys.executable, "-c", py_sh, res_amb.stdout.strip(), "0"],
                                    capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_sh.returncode, 0, res_sh.stderr + res_sh.stdout)
            self.assertIn("fail 'ambiguous auto-discovery for model_llm:", res_sh.stdout)

            # ggml-model-f16.gguf with llama metadata must classify as LLM (not Whisper),
            # and paddleocr-embed.gguf with paddleocr metadata must exclusively classify as OCR.
            d_ggml = Path(root).resolve() / "ggml_name"
            d_ggml.mkdir()
            self._write_minimal_gguf(d_ggml / "ggml-model-f16.gguf", "llama")
            res_g = subprocess.run([sys.executable, "-c", py_disc, str(d_ggml), "0"],
                                   capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_g.returncode, 0, res_g.stderr + res_g.stdout)
            fg = json.loads(res_g.stdout.strip())
            self.assertTrue(fg["model_llm"].endswith("ggml-model-f16.gguf"), fg)
            self.assertEqual(fg["model_whisper"], "", fg)

            d_ocr_emb = Path(root).resolve() / "ocr_embed_name"
            d_ocr_emb.mkdir()
            self._write_minimal_gguf(d_ocr_emb / "paddleocr-embed.gguf", "paddleocr")
            self._write_minimal_gguf(d_ocr_emb / "mmproj.gguf", "clip")
            res_oe = subprocess.run([sys.executable, "-c", py_disc, str(d_ocr_emb), "0"],
                                    capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_oe.returncode, 0, res_oe.stderr + res_oe.stdout)
            foe = json.loads(res_oe.stdout.strip())
            self.assertTrue(foe["model_ocr"].endswith("paddleocr-embed.gguf"), foe)
            self.assertEqual(foe["model_embed"], "", foe)

    def test_strict_stats_sd_whisper_and_ocr_assertions(self):
        py_stats = self._extract_heredoc("PY_STATS")
        py_sd = self._extract_heredoc("PY_SD")
        py_whisper = self._extract_heredoc("PY_WHISPER")
        py_ocr = self._extract_heredoc("PY_OCR")
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            # 1. Missing [cv84x6-ggml-stats] must ALWAYS fail.
            cpu_log = work / "cpu.log"
            cpu_log.write_text("CPU only\n")
            res_st = subprocess.run([sys.executable, "-c", py_stats, str(cpu_log), "0", "0", "1"],
                                    capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_st.returncode, 0)

            # 2. SD constant RGB(127,127,127) PNG must fail; textured PNG must pass.
            sd_log = work / "sd.log"
            sd_log.write_text("sampling completed\n")
            const_png = work / "const.png"
            self._write_png(const_png, 32, 32, lambda x, y: (127, 127, 127))
            res_sd_bad = subprocess.run([sys.executable, "-c", py_sd, str(const_png), str(sd_log), "32", "32"],
                                        capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_sd_bad.returncode, 0)

            grad_png = work / "grad.png"
            self._write_png(grad_png, 32, 32, lambda x, y: ((x * 7) % 256, (y * 7) % 256, ((x + y) * 5) % 256))
            res_sd_ok = subprocess.run([sys.executable, "-c", py_sd, str(grad_png), str(sd_log), "32", "32"],
                                       capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_sd_ok.returncode, 0, res_sd_ok.stderr + res_sd_ok.stdout)

            # 3. Whisper missing stats or missing expected keyword must fail.
            w_out = work / "whisper.out"
            w_err = work / "whisper.err"
            w_out.write_text("the quick brown fox\n")
            w_err.write_text("CV84X6 backend loaded\n")
            res_w_bad = subprocess.run([sys.executable, "-c", py_whisper, str(w_out), str(w_err), "1", ""],
                                       capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_w_bad.returncode, 0)
            w_err.write_text(
                "[cv84x6-ggml-stats] graphs=2 llm_fused=0 mtp_fused=0 vit_fused=0 "
                "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=0 multi_fullnet=2\n"
            )
            res_w_miss = subprocess.run([sys.executable, "-c", py_whisper, str(w_out), str(w_err), "1", "elephant"],
                                        capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_w_miss.returncode, 0)
            res_w_ok = subprocess.run([sys.executable, "-c", py_whisper, str(w_out), str(w_err), "1", "brown fox"],
                                      capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_w_ok.returncode, 0, res_w_ok.stderr + res_w_ok.stdout)
            self.assertIn("grade=speech_keyword_verified", res_w_ok.stdout)

            # Timestamp-only Whisper output must fail; timestamp + real speech must pass.
            w_ts_only = work / "whisper_ts_only.out"
            w_ts_only.write_text("[00:00:00.000 --> 00:00:02.000]\n")
            res_ts_bad = subprocess.run([sys.executable, "-c", py_whisper, str(w_ts_only), str(w_err), "1", ""],
                                        capture_output=True, text=True, timeout=15, check=False)
            self.assertNotEqual(res_ts_bad.returncode, 0)
            w_ts_ok = work / "whisper_ts_ok.out"
            w_ts_ok.write_text("[00:00:00.000 --> 00:00:02.000] hello\n")
            res_ts_ok = subprocess.run([sys.executable, "-c", py_whisper, str(w_ts_ok), str(w_err), "1", "hello"],
                                       capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(res_ts_ok.returncode, 0, res_ts_ok.stderr + res_ts_ok.stdout)

            # --whisper-expect must be forwarded in SSH REMOTE_ARGS and release-gate.yml.
            smoke_src = SMOKE.read_text(encoding="utf-8")
            wf_src = (SMOKE.parents[1] / ".github" / "workflows" / "release-gate.yml").read_text(encoding="utf-8")
            self.assertIn('REMOTE_ARGS+=(--whisper-expect "${WHISPER_EXPECT}")', smoke_src)
            self.assertIn("--whisper-expect", wf_src)

            # 4. OCR returning "OK" or error/degenerate outputs across all 3 modes must fail; valid text/table/formula must pass.
            ocr_err = work / "ocr.err"
            ocr_err.write_text(
                "[cv84x6-ggml-stats] graphs=2 llm_fused=1 mtp_fused=0 vit_fused=1 "
                "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=1 multi_fullnet=2\n"
            )
            bad_ocr_cases = {
                "text": ["OK\n", "OCR TEST FAILED\n"],
                "table": ["OK\n", "<table>404\n"],
                "formula": ["OK\n", "ERROR - no result\n"],
            }
            for mode, samples in bad_ocr_cases.items():
                for idx, content in enumerate(samples):
                    bad_out = work / f"ocr_{mode}_bad_{idx}.out"
                    bad_out.write_text(content)
                    res_bad = subprocess.run([sys.executable, "-c", py_ocr, mode, str(bad_out), str(ocr_err), "0"],
                                             capture_output=True, text=True, timeout=15, check=False)
                    self.assertNotEqual(res_bad.returncode, 0, f"expected OCR {mode} {content!r} to fail")

            good_cases = {
                "text": "CV84X6 OCR TEST STATUS PASS 2026\n",
                "table": "| ITEM | VAL | CORE |\n| --- | --- | --- |\n| NPU | 4 | 4 |\n",
                "formula": "E = m * c^2\n",
            }
            for mode, content in good_cases.items():
                good_out = work / f"ocr_{mode}_ok.out"
                good_out.write_text(content)
                res_ok = subprocess.run([sys.executable, "-c", py_ocr, mode, str(good_out), str(ocr_err), "0"],
                                        capture_output=True, text=True, timeout=15, check=False)
                self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
                self.assertIn("whole_graph_fallback=0 cpu_fallback_ops=1", res_ok.stdout)

    def test_omni_duplex_1based_unit5_cadence_and_input_id(self):
        src = SMOKE.read_text(encoding="utf-8")
        block = src[src.index("duplex_case_dir = "):src.index("# 3. 540x960 Multi-Slice Vision Gate")]
        pcm = base64.b64encode(struct.pack("<4800f", *([0.125, -0.125] * 2400))).decode()

        class FakeClock:
            def __init__(self, slow: int, bad_id: bool = False, missing_id: bool = False):
                self.t = 0.0
                self.slow = slow
                self.bad_id = bad_id
                self.missing_id = missing_id
                self.sent = []
            def monotonic(self):
                return self.t
            def sleep(self, dt: float):
                self.t += dt
            def on_send(self, d):
                self.sent.append((d["input"]["input_id"], round(self.t, 2)))
            def on_recv(self):
                self.t += 1.1 if len(self.sent) == self.slow else 0.01
                ev = {"type": "response.output.delta", "kind": "listen"}
                if not self.missing_id:
                    ev["input_id"] = "unrelated" if self.bad_id else self.sent[-1][0]
                return ev

        class FakeWS:
            def __init__(self, clk):
                self.clk = clk
            def send_json(self, d):
                self.clk.on_send(d)
            def recv_json(self, timeout):
                return self.clk.on_recv()
            def close(self):
                pass

        def run_case(slow: int, bad_id: bool = False, missing_id: bool = False):
            clk = FakeClock(slow, bad_id, missing_id)
            ns = dict(
                os=os, sys=sys, base64=base64, sid="mock", assets_dir="",
                time=clk, ws=FakeWS(clk), fallback_wav="", fallback_img=os.devnull,
                wav_to_f32_b64=lambda _: pcm, close_session=lambda _: None, unit5_max_ms=880.0,
            )
            try:
                exec(block, ns)  # noqa: S102
                return True, ns["unit5_ms"], clk.sent, ns["unit_intervals_s"]
            except SystemExit as exc:
                return False, str(exc), clk.sent, ns.get("unit_intervals_s", [])

        ok0, u5_0, sent0, iv0 = run_case(0)
        self.assertTrue(ok0, u5_0)
        self.assertEqual(u5_0, 10.0)
        self.assertEqual([t for _, t in sent0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(iv0, [1.0, 1.0, 1.0, 1.0, 1.0])

        ok5, msg5, _, _ = run_case(5)
        self.assertFalse(ok5)
        self.assertIn("unit#5 latency 1100.0 ms", msg5)

        ok6, u5_6, _, _ = run_case(6)
        self.assertTrue(ok6, u5_6)

        ok_bad, msg_bad, _, _ = run_case(0, bad_id=True)
        self.assertFalse(ok_bad)
        self.assertIn("input_id mismatch", msg_bad)

        ok_miss, msg_miss, _, _ = run_case(0, missing_id=True)
        self.assertFalse(ok_miss)
        self.assertIn("UNVERIFIED input_id correlation", msg_miss)

    def test_wrapper_gate_rejects_all_four_bad_defaults(self):
        src = SMOKE.read_text(encoding="utf-8")
        lines = src.splitlines()
        s = next(i for i, ln in enumerate(lines) if 'grep -Fq "exec \\"${PREFIX}/libexec/omni/bin/llama-omni-server\\""' in ln)
        e = next(i for i in range(s, len(lines)) if '[[ "${wrap_rc}" -eq 0 ]]' in lines[i])
        checker = "\n".join(lines[s:e + 1])

        build_debs = (SMOKE.parents[1] / "packaging" / "build_debs.sh").read_text(encoding="utf-8")
        m = re.search(r"write_omni_wrapper\(\)\s*\{.*?\n\}", build_debs, re.S)
        self.assertIsNotNone(m)

        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            (w / "bin").mkdir()
            (w / "libexec" / "omni" / "bin").mkdir(parents=True)
            func_sh = w / "func.sh"
            func_sh.write_text(m.group(0) + "\n")
            gen_env = {
                "PATH": "/usr/bin:/bin",
                "INSTALL_PREFIX": str(w),
                "PKG_BIN": str(w / "bin"),
                "V3_PLUGIN_INSTALLED": str(w / "libexec/llama/lib/libggml-cv84x6.so"),
                "WHISPER_PLUGIN_INSTALLED": str(w / "libexec/whisper/lib/libggml-cv84x6.so"),
                "V4_PLUGIN_INSTALLED": str(w / "libexec/sd/lib/libggml-cv84x6.so"),
                "OMNI_PLUGIN_INSTALLED": str(w / "libexec/omni/lib/libggml-cv84x6.so"),
            }
            subprocess.run(["bash", "-c", f"source '{func_sh}' && write_omni_wrapper llama-omni-server"],
                           env=gen_env, check=True)
            wrap_file = w / "bin" / "llama-omni-server"
            orig_text = wrap_file.read_text(encoding="utf-8")

            def run_check():
                return subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", checker],
                    env={"PATH": "/usr/bin:/bin", "PREFIX": str(w), "TMPDIR": str(w)},
                    capture_output=True, text=True, timeout=15, check=False,
                ).returncode

            self.assertEqual(run_check(), 0)
            mutations = [
                ("warmup", "SPEECH:-1", "SPEECH:-0"),
                ("device", "gpu:0", "gpu:1"),
                ("backend", "libggml-cv84x6.so", "bad.so"),
                ("override", 'export OMNI_O5_WARMUP_SPEECH="${OMNI_O5_WARMUP_SPEECH:-1}"', "export OMNI_O5_WARMUP_SPEECH=1"),
            ]
            for label, old, new in mutations:
                mutated = orig_text.replace(old, new)
                self.assertNotEqual(mutated, orig_text, label)
                wrap_file.write_text(mutated, encoding="utf-8")
                self.assertNotEqual(run_check(), 0, f"bad wrapper mutation {label!r} must fail")

    def test_coverage_no_legacy_substitution_g7a_partial_and_multislice_evidence(self):
        py_cov = self._extract_heredoc("PY_COV")
        ids = (
            "g7a_silicon_fuzz suite_zero_env llm_bench_poison embed_vector rerank_scoring "
            "ocr_paddleocr_vl whisper_asr sd_diffusion omni_duplex_tts cleanup_readback"
        ).split()

        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()

            def run_cov(overrides, all_suites=1, allow_skip_g7a=0, drop=()):
                recs = {
                    gid: {"id": gid, "status": "PASS", "metrics": {}}
                    for gid in ids if gid not in drop
                }
                if "whisper_asr" in recs:
                    recs["whisper_asr"]["metrics"] = {"grade": "speech_keyword_verified"}
                if "omni_duplex_tts" in recs:
                    recs["omni_duplex_tts"]["metrics"] = {
                        "vision_540x960_slices_logged": 4,
                        "vision_turn_whole_graph_fallback": 0,
                    }
                for gid, val in overrides.items():
                    recs[gid] = val
                ev = w / "events.jsonl"
                ev.write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
                return subprocess.run(
                    [sys.executable, "-c", py_cov, str(ev), str(all_suites), str(allow_skip_g7a)],
                    capture_output=True, text=True, timeout=15, check=False,
                )

            # Complete full suite PASS
            r_ok = run_cov({})
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertEqual(r_ok.stdout.strip(), "PASS")

            # G7-A skipped under --allow-skip-g7a must NEVER claim full PASS (PARTIAL_PASS)
            r_skip = run_cov({"g7a_silicon_fuzz": {"id": "g7a_silicon_fuzz", "status": "SKIPPED", "metrics": {}}},
                             all_suites=1, allow_skip_g7a=1)
            self.assertEqual(r_skip.returncode, 0, r_skip.stderr)
            self.assertEqual(r_skip.stdout.strip(), "PARTIAL_PASS")

            # Legacy g7b_hybrid cannot substitute for missing llm_bench_poison
            r_leg = run_cov({"g7b_hybrid": {"id": "g7b_hybrid", "status": "PASS", "metrics": {}}},
                            drop=("llm_bench_poison",))
            self.assertNotEqual(r_leg.returncode, 0)
            self.assertIn("llm_bench_poison=NOT_RUN", r_leg.stderr)

            # Synthetic or non-keyword Whisper cannot pass --all-suites
            for bad_grade in ("synthetic_audio_path_smoke", "speech_nonempty"):
                r_w = run_cov({"whisper_asr": {"id": "whisper_asr", "status": "PASS", "metrics": {"grade": bad_grade}}})
                self.assertNotEqual(r_w.returncode, 0, bad_grade)

            # Unverified Omni multi-slice (<=1 slice or missing turn fallback) cannot pass --all-suites
            for bad_omni in (
                {"vision_540x960_slices_logged": 0, "vision_turn_whole_graph_fallback": None},
                {"vision_540x960_slices_logged": 1, "vision_turn_whole_graph_fallback": 0},
                {"vision_540x960_slices_logged": 4, "vision_turn_whole_graph_fallback": None},
            ):
                r_o = run_cov({"omni_duplex_tts": {"id": "omni_duplex_tts", "status": "PASS", "metrics": bad_omni}})
                self.assertNotEqual(r_o.returncode, 0, bad_omni)

    def test_deb_lifecycle_partial_install_cleanup_and_preexisting_guard(self):
        src = SMOKE.read_text(encoding="utf-8")

        def seg(start, end):
            i = src.index(start)
            return src[i:src.index(end, i)]

        cleanup = seg("cleanup_on_exit() {", "\nSMOKE_PROC_REGEX=")
        install = seg("    # Refuse to overwrite, displace, or remove", "    run_four_suite_zero_env_gate\nelif")
        purge = seg('if [[ "${INSTALLED_DEBS}" -eq 1 && "${PRE_EXISTING_PKG:-0}" == "0" ]]; then',
                    "\n# Final hardware, dmesg")

        def isolate(x):
            return x.replace("/data/llama-data", '"$wd"').replace("/opt/sophon/", '"$wd"/opt/').replace("/etc/", '"$wd"/etc/')

        preamble = r'''
set -eu -o pipefail
wd=$1
PRE_EXISTING_PKG=$2
PRE_EXISTING_PKG_VER=old
MODE=$3
LEGACY_CONFLICT=${4:-}
PKG_DEB=fixture
DEB_CONFLICTS="cv84x6-gguf-jit-omni, cv84x6-llama-cpp, libggml-cv84x6"
DEB_REPLACES="cv84x6-gguf-jit-omni, cv84x6-llama-cpp, libggml-cv84x6"
DEB_BREAKS="cv84x6-gguf-jit-omni, cv84x6-llama-cpp, libggml-cv84x6"
INSTALLED_DEBS=0
RUN_SUCCEEDED=0
PURGED_OK=0
t0_deb=0
CHILD_PIDS=()
GATES=()
state=absent
if [[ "$PRE_EXISTING_PKG" == 1 ]]; then state=old; fi
dpkg-query() {
    if [[ -n "$LEGACY_CONFLICT" && "$3" == "$LEGACY_CONFLICT" ]]; then
        if [[ "$2" == *Version* ]]; then echo "1.0.0"; else echo "install ok installed"; fi
        return 0
    fi
    [[ "$3" == cv84x6-gguf-jit ]] || return 1
    case "$state" in
        absent) return 1;;
        unconfigured) echo "install ok unpacked";;
        old|new) if [[ "$2" == *Version* ]]; then echo "$state"; else echo "install ok installed"; fi;;
    esac
}
emit_reports() { echo "emit=$1 state=$state"; }
record_gate() { echo "regular-gate=$4 state=$state"; }
fail() { echo "failure $*" >&2; exit 2; }
run_sudo() {
    case "$*" in
        *"apt-get install --no-remove"*) state=new; if [[ "$MODE" == partial ]]; then state=unconfigured; return 100; fi;;
        *"apt-get purge"*) state=absent;;
        *) exit 70;;
    esac
}
'''
        code = (
            preamble + isolate(cleanup) + "\ntrap cleanup_on_exit EXIT\n"
            + install + '\nif [[ "$MODE" == fail ]]; then exit 32; fi\n'
            + isolate(purge) + "\nRUN_SUCCEEDED=1\n"
        )
        for pre, mode, exp_rc, exp_state in (
            (0, "fail", 32, "absent"),
            (0, "partial", 100, "absent"),
            (0, "success", 0, "absent"),
            (1, "fail", 2, "old"),
            (1, "partial", 2, "old"),
            (1, "success", 2, "old"),
        ):
            with tempfile.TemporaryDirectory(dir=".") as tmp:
                wd = str(Path(tmp).resolve())
                proc = subprocess.run(
                    ["bash", "-c", code, "fixture", wd, str(pre), mode],
                    cwd=wd, env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True, check=False,
                )
                self.assertEqual(proc.returncode, exp_rc, (pre, mode, proc.stdout, proc.stderr))
                self.assertIn(f"state={exp_state}", proc.stdout, (pre, mode, proc.stdout, proc.stderr))

        # Pre-existing legacy split packages must be blocked with rc=2 before apt-get runs.
        for legacy_pkg in ("cv84x6-gguf-jit-omni", "cv84x6-llama-cpp", "libggml-cv84x6"):
            with tempfile.TemporaryDirectory(dir=".") as tmp:
                wd = str(Path(tmp).resolve())
                proc = subprocess.run(
                    ["bash", "-c", code, "fixture", wd, "0", "success", legacy_pkg],
                    cwd=wd, env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True, check=False,
                )
                self.assertEqual(proc.returncode, 2, (legacy_pkg, proc.stdout, proc.stderr))
                self.assertIn("state=absent", proc.stdout, (legacy_pkg, proc.stdout, proc.stderr))
                self.assertIn(legacy_pkg, proc.stderr)

    def test_unreadable_dmesg_marked_unverified_and_fails(self):
        stats_line = (
            "[cv84x6-ggml-stats] graphs=1 llm_fused=1 mtp_fused=0 vit_fused=0 "
            "mode=npu fallback=0 host_mock_matched=0 cpu_fallback_ops=0 multi_fullnet=1"
        )
        with tempfile.TemporaryDirectory(dir=".") as root:
            work = Path(root).resolve()
            poison_line_file = work / "poison.txt"
            poison_line_file.write_text(
                "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=1 heap_mask=0x1\n"
                "[cv84x6-ggml]   ION heap 0: avail=12288.0 MiB / total=12288.0 MiB avail_bytes=12884901888 total_bytes=12884901888\n"
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=12884901888\n"
            )
            script, model, fake_bin, env = self._prepare_smoke_fixture(work, stats_line, poison_line_file)
            # Make dmesg fail (simulating dmesg_restrict=1 without privilege).
            dmesg_bin = fake_bin / "dmesg"
            dmesg_bin.write_text("#!/usr/bin/env bash\necho 'dmesg: read kernel buffer failed: Operation not permitted' >&2\nexit 1\n")
            dmesg_bin.chmod(0o700)

            out = self.rejected(
                script, "--allow-skip-g7a", "--allow-partial", "--skip-deb-lifecycle",
                "--poison-mib", "1024", "--model-hybrid", str(model), "--work-dir", str(work),
                env=env,
            )
            self.assertIn("dmesg_new_errs  = UNVERIFIED", out)

    def test_r3_bench_depth_coverage_discovery_ocr_aligned_and_omni_contracts(self):
        # 1. B6: strict d=0 vs d=1024 bench parsing + required non-empty Whisper/Omni metrics + workflow G7-A guard
        py_bench = self._extract_heredoc("PY_LLM_BENCH")
        py_cov = self._extract_heredoc("PY_COV")
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            d0 = w / "d0.log"
            d1 = w / "d1024.log"
            t_d0 = "| tiny | CV84X6 | pp512 | 118.79 ± 0.00 |\n| tiny | CV84X6 | tg128 | 10.50 ± 0.00 |\n"
            t_d1024 = "| tiny | CV84X6 | pp512 @ d1024 | 114.13 ± 0.00 |\n| tiny | CV84X6 | tg128 @ d1024 | 15.43 ± 0.00 |\n"
            t_d64 = "| tiny | CV84X6 | pp512 @ d64 | 118.79 ± 0.00 |\n| tiny | CV84X6 | tg128 @ d64 | 10.50 ± 0.00 |\n"
            d0.write_text(t_d0)
            d1.write_text(t_d1024)
            r_ok = subprocess.run([sys.executable, "-c", py_bench, str(d0), str(d1), "0"],
                                  capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertAlmostEqual(json.loads(r_ok.stdout)["d1024_tg128"], 15.43)
            for bad_d1 in (t_d0, t_d64, t_d1024.splitlines()[0]):
                d1.write_text(bad_d1)
                r_bad = subprocess.run([sys.executable, "-c", py_bench, str(d0), str(d1), "0"],
                                       capture_output=True, text=True, timeout=15, check=False)
                self.assertNotEqual(r_bad.returncode, 0, bad_d1)

            ids = (
                "g7a_silicon_fuzz suite_zero_env llm_bench_poison embed_vector rerank_scoring "
                "ocr_paddleocr_vl whisper_asr sd_diffusion omni_duplex_tts cleanup_readback"
            ).split()
            for tag in ("empty-omni", "no-whisper-metrics"):
                rows = {i: {"id": i, "status": "PASS", "metrics": {}} for i in ids}
                rows["whisper_asr"]["metrics"] = {"grade": "speech_keyword_verified"}
                rows["omni_duplex_tts"]["metrics"] = {
                    "vision_540x960_slices_logged": 2,
                    "vision_turn_whole_graph_fallback": 0,
                }
                if tag == "empty-omni":
                    rows["omni_duplex_tts"]["metrics"].clear()
                else:
                    del rows["whisper_asr"]["metrics"]
                ev = w / f"{tag}.jsonl"
                ev.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
                r_cov = subprocess.run([sys.executable, "-c", py_cov, str(ev), "1", "0"],
                                       capture_output=True, text=True, timeout=15, check=False)
                self.assertNotEqual(r_cov.returncode, 0, tag)

            wf_src = (SMOKE.parents[1] / ".github" / "workflows" / "release-gate.yml").read_text(encoding="utf-8")
            self.assertNotIn("ARGS+=(--allow-skip-g7a)", wf_src)

        # 2. M2: explicit reservation by (st_dev, st_ino), hardlink dedup, architecture precedence, unpaired OCR
        src = SMOKE.read_text(encoding="utf-8")
        fn = src[src.index("auto_discover_models() {"):src.index("# Dry-Run Mode (Hardware-Free CI")]
        names = "MODEL_LLM MODEL_EMBED MODEL_RERANK MODEL_OCR MMPROJ_OCR MODEL_WHISPER MODEL_SD MODEL_OMNI_DIR".split()
        probe = 'set -euo pipefail\nfail(){ echo "$*" >&2; exit 1; }\n' + fn + "\nauto_discover_models\n" + "\n".join(
            f'echo "{k}=${k}"' for k in names
        )
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()

            def run_disc(mdir, **pre):
                env = dict(PATH=os.environ["PATH"], DRY_RUN="0", MODEL_DIR=str(mdir), **dict.fromkeys(names, ""))
                env.update({k: str(v) for k, v in pre.items()})
                r = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, env=env, timeout=15, check=False)
                parsed = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
                return r.returncode, parsed, r.stderr

            # Known non-OCR arch named paddleocr.gguf must NOT become OCR
            dq = w / "qwen2vl"
            dq.mkdir()
            self._write_minimal_gguf(dq / "paddleocr.gguf", "qwen2vl")
            self._write_minimal_gguf(dq / "mmproj.gguf", "clip")
            rc_q, out_q, _ = run_disc(dq)
            self.assertEqual(rc_q, 0)
            self.assertEqual(out_q["MODEL_OCR"], "")

            dw = w / "whisper"
            dw.mkdir()
            self._write_minimal_gguf(dw / "paddleocr.gguf", "whisper")
            self._write_minimal_gguf(dw / "mmproj.gguf", "clip")
            rc_w, out_w, _ = run_disc(dw)
            self.assertEqual(rc_w, 0)
            self.assertEqual(out_w["MODEL_OCR"], "")
            self.assertTrue(out_w["MODEL_WHISPER"].endswith("paddleocr.gguf"))

            # Explicit MODEL_EMBED and hardlink alias must not also be selected as MODEL_LLM
            dd = w / "dense"
            dd.mkdir()
            m = dd / "dense.gguf"
            self._write_minimal_gguf(m, "llama")
            rc_e, out_e, _ = run_disc(dd, MODEL_EMBED=m)
            self.assertEqual(rc_e, 0)
            self.assertEqual(out_e["MODEL_LLM"], "")

            alias = dd / "alias-embed.gguf"
            alias.hardlink_to(m)
            rc_h, out_h, _ = run_disc(dd)
            self.assertEqual(rc_h, 0)
            self.assertTrue(out_h["MODEL_EMBED"].endswith("alias-embed.gguf"))
            self.assertEqual(out_h["MODEL_LLM"], "")
            alias.unlink()

            # Dense llama renamed sd1.5.gguf must follow parsed architecture -> LLM (not SD)
            m_sd = dd / "sd1.5.gguf"
            m.rename(m_sd)
            rc_r, out_r, _ = run_disc(dd)
            self.assertEqual(rc_r, 0)
            self.assertEqual(out_r["MODEL_SD"], "")
            self.assertTrue(out_r["MODEL_LLM"].endswith("sd1.5.gguf"))

            # Unpaired paddleocr arch renamed reader.gguf must NEVER become LLM and must warn missing mmproj
            do = w / "unpaired_ocr"
            do.mkdir()
            self._write_minimal_gguf(do / "reader.gguf", "paddleocr")
            rc_o, out_o, err_o = run_disc(do)
            self.assertEqual(rc_o, 0)
            self.assertEqual(out_o["MODEL_LLM"], "")
            self.assertEqual(out_o["MODEL_OCR"], "")
            self.assertIn("missing mmproj", err_o)

        # 3. M3: LaTeX aligned OCR formula normalization
        py_ocr = self._extract_heredoc("PY_OCR")
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            err = w / "ocr.err"
            err.write_text("")
            out = w / "ocr.out"
            for ok_formula in (
                r"\[\begin{aligned}A+B&=C\\E&=MC2\end{aligned}\]",
                r"\begin{align*}A + B &= C\end{align*}",
                "A+B=C",
            ):
                out.write_text(ok_formula + "\n")
                r = subprocess.run([sys.executable, "-c", py_ocr, "formula", str(out), str(err), "0"],
                                   capture_output=True, text=True, timeout=15, check=False)
                self.assertEqual(r.returncode, 0, (ok_formula, r.stdout, r.stderr))
            for bad_formula in (r"\[x=y\]", "ERROR - no result"):
                out.write_text(bad_formula + "\n")
                r = subprocess.run([sys.executable, "-c", py_ocr, "formula", str(out), str(err), "0"],
                                   capture_output=True, text=True, timeout=15, check=False)
                self.assertNotEqual(r.returncode, 0, bad_formula)

        # 4. M4: Omni upstream multi-slice log formats + delayed historical audio in 1 Hz duplex
        vision_block = src.split("# 3. 540x960 Multi-Slice Vision Gate", 1)[1]
        vision_block = vision_block[vision_block.index("log_pos_before_ms = "):vision_block.index("\nPY_OMNI\n")]
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            log = w / "omni.log"
            img = w / "img.png"
            img.write_bytes(b"PNG")
            for n in (2, 4):
                zero = "[cv84x6-ggml-turn] graph=7 llm_fused=0 vit_fused=1 fallback=0 cpu_fallback_ops=0\n"
                batch = f"encode: {n} slices batch-encoded in 8.00 ms\nencode: image encoded in 8.00 ms by vision ({n + 1} chunks, {(n + 1) * 64} total tokens, grid: 1x{n})\n"
                serial = f"encode: {n} slice(s) encoded serially in 8.00 ms\n"
                dbg = "".join(f"slice_image: slice {i}: x=0, y={i * 14}, size=14x14\n" for i in range(n))
                for delta in (batch + zero, serial + zero, dbg + batch + zero):
                    log.write_text("warmup\n")
                    class _FV:
                        def __init__(self, *a, **kw): pass
                        def send_json(self, obj):
                            if obj["type"] == "session.init":
                                self.ev = {"type": "session.created", "session_id": "s"}
                            else:
                                with log.open("a") as fh:
                                    fh.write(delta)
                                self.ev = {"type": "response.done", "text": "image"}
                        def recv_json(self, timeout): return self.ev
                        def close(self): pass
                    import contextlib, io
                    ns = dict(os=os, base64=base64, json=json, sys=sys, re=re, srv_log_path=str(log),
                              SimpleWS=_FV, port=0, close_session=lambda _: None, duplex_case_dir="",
                              fallback_img=str(img), simplex_wav_info={"peak": 0.2},
                              unit_wall_ms=[10] * 6, unit_intervals_s=[1] * 5, unit5_ms=10, unit5_max_ms=880)
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(vision_block, ns)  # noqa: S102
                    mo = json.loads(buf.getvalue())
                    self.assertEqual(mo["vision_540x960_slices_logged"], n)
                    self.assertEqual(mo["vision_turn_whole_graph_fallback"], 0)

        duplex_block = src[src.index("duplex_case_dir = "):src.index("# 3. 540x960 Multi-Slice Vision Gate")]
        pcm = base64.b64encode(struct.pack("<4800f", *([0.125, -0.125] * 2400))).decode()
        for mode, expect_ok in (("lag", True), ("lag_unknown", False), ("old_done", False)):
            class _LagClk:
                t = 0.0
                def __init__(self): self.sent = []; self.echoed = False
                def monotonic(self): return self.t
                def sleep(self, dt): self.t += dt
                def event(self):
                    self.t += 0.01
                    if len(self.sent) == 1:
                        return {"type": "response.done", "input_id": self.sent[0], "text": "Hello"}
                    if len(self.sent) == 2 and not self.echoed:
                        self.echoed = True
                        if mode == "old_done":
                            return {"type": "response.done", "input_id": self.sent[0]}
                        return {
                            "type": "response.output.delta", "kind": "audio",
                            "input_id": self.sent[0] if mode == "lag" else "unknown", "audio": pcm,
                        }
                    return {"type": "response.output.delta", "kind": "listen", "input_id": self.sent[-1]}
            clk = _LagClk()
            class _LagWS:
                def send_json(self, d): clk.sent.append(d["input"]["input_id"])
                def recv_json(self, timeout): return clk.event()
                def close(self): pass
            ns = dict(os=os, sys=sys, base64=base64, sid="mock", assets_dir="", time=clk, ws=_LagWS(),
                      fallback_wav="", fallback_img=os.devnull, wav_to_f32_b64=lambda _: pcm,
                      close_session=lambda _: None, unit5_max_ms=880.0)
            if expect_ok:
                exec(duplex_block, ns)  # noqa: S102
                self.assertEqual(ns["unit5_ms"], 10.0)
            else:
                with self.assertRaises(SystemExit):
                    exec(duplex_block, ns)  # noqa: S102

    def test_exact_byte_poison_single_side_ocr_full_line_formula_and_per_event_omni(self):
        # 1. Exact integer byte ION poison checks (reject rounded 1024.0 MiB when short by 4 KiB / 32 KiB,
        #    reject legacy float-only boundary records, and enforce exact 64 MiB avail_bytes exemption).
        from check_ggml_stats import check_poison
        init2 = (
            "[cv84x6-ggml] initialized BareRuntime dev=0 mode=SoC mmap=1 "
            "cores=[0-3] (start=0 count=4 hw_base_msg_id=0) heaps=2 heap_mask=0x3\n"
        )
        h0 = (
            "[cv84x6-ggml]   ION heap 0: avail=1200.0 MiB / total=1200.0 MiB "
            "avail_bytes=1258291200 total_bytes=1258291200\n"
        )
        p0 = (
            "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=0 "
            "with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=1258291200\n"
        )
        # Exact 1024 MiB on both heaps -> PASS
        ok_both = [
            init2, h0,
            "[cv84x6-ggml]   ION heap 1: avail=1088.0 MiB / total=1088.0 MiB avail_bytes=1140850688 total_bytes=1140850688\n",
            p0,
            "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=1140850688\n",
        ]
        self.assertEqual(len(check_poison(1024.0, ok_both)), 2)

        # Exact 64 MiB exempt heap 1 -> PASS
        ok_exempt = [
            init2, h0,
            "[cv84x6-ggml]   ION heap 1: avail=64.0 MiB / total=64.0 MiB avail_bytes=67108864 total_bytes=67108864\n",
            p0,
        ]
        self.assertEqual(len(check_poison(1024.0, ok_exempt)), 1)

        # Short by 4096 B, 32768 B, 65536 B, forged MiB vs poison_bytes, legacy float-only boundary,
        # legacy 64.0 MiB avail boundary, and 64 MiB + 32 KiB non-exempt heap -> ALL REJECT
        bad_poison_logs = [
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=1088.0 MiB / total=1088.0 MiB avail_bytes=1140846592 total_bytes=1140850688\n",
                p0,
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073737728 avail_bytes=1140846592\n",
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=1088.0 MiB / total=1088.0 MiB avail_bytes=1140817920 total_bytes=1140850688\n",
                p0,
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073709056 avail_bytes=1140817920\n",
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=1087.9 MiB / total=1088.0 MiB avail_bytes=1140785152 total_bytes=1140850688\n",
                p0,
                "[cv84x6-ggml] poisoned and released 1023.9 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073676288 avail_bytes=1140785152\n",
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=1088.0 MiB / total=1088.0 MiB avail_bytes=1140850688 total_bytes=1140850688\n",
                p0,
                "[cv84x6-ggml] poisoned and released 1023.9 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=1073741824 avail_bytes=1140850688\n",
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=1088.0 MiB / total=1088.0 MiB\n",
                p0,
                "[cv84x6-ggml] poisoned and released 1024.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF\n",
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=64.0 MiB / total=64.0 MiB\n",
                p0,
            ],
            [
                init2, h0,
                "[cv84x6-ggml]   ION heap 1: avail=64.0 MiB / total=65.0 MiB avail_bytes=67141632 total_bytes=68157440\n",
                p0,
                "[cv84x6-ggml] poisoned and released 0.0 MiB ION on dev=0 heap=1 with 0x7FFF7FFF poison_bytes=32768 avail_bytes=67141632\n",
            ],
        ]
        for bad_log in bad_poison_logs:
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad_log}"):
                check_poison(1024.0, bad_log)

        # 2. Single-sided explicit OCR discovery: anchors to same directory without cross-directory mixing,
        #    rejects missing/ambiguous partner, and preserves exclusivity against other roles.
        src = SMOKE.read_text(encoding="utf-8")
        fn = src[src.index("auto_discover_models() {"):src.index("# Dry-Run Mode (Hardware-Free CI")]
        names = "MODEL_LLM MODEL_EMBED MODEL_RERANK MODEL_OCR MMPROJ_OCR MODEL_WHISPER MODEL_SD MODEL_OMNI_DIR".split()
        probe = 'set -euo pipefail\nfail(){ echo "$*" >&2; exit 1; }\n' + fn + "\nauto_discover_models\n" + "\n".join(
            f'echo "{k}=${k}"' for k in names
        )
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            dir_a = w / "A"
            dir_a.mkdir()
            m_a = dir_a / "doc-ocr.gguf"
            mm_a = dir_a / "doc-ocr-mmproj.gguf"
            self._write_minimal_gguf(m_a, "paddleocr")
            self._write_minimal_gguf(mm_a, "clip")

            def run_disc(mdir, **pre):
                env = dict(PATH=os.environ["PATH"], DRY_RUN="0", MODEL_DIR=str(mdir), **dict.fromkeys(names, ""))
                env.update({k: str(v) for k, v in pre.items()})
                r = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, env=env, timeout=15, check=False)
                parsed = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
                return r.returncode, parsed, r.stderr

            # Single directory: auto, explicit main, explicit mmproj, both -> all pair A/main + A/mmproj
            for pre in ({}, {"MODEL_OCR": m_a}, {"MMPROJ_OCR": mm_a}, {"MODEL_OCR": m_a, "MMPROJ_OCR": mm_a}):
                rc, out_m, err = run_disc(w, **pre)
                self.assertEqual(rc, 0, (pre, err))
                self.assertEqual((out_m["MODEL_OCR"], out_m["MMPROJ_OCR"]), (str(m_a), str(mm_a)), pre)
                self.assertEqual(out_m["MODEL_LLM"], "")

            # Two directories (A + B): full auto refuses ambiguity; single-sided explicit A pairs ONLY A (never B!)
            dir_b = w / "B"
            dir_b.mkdir()
            self._write_minimal_gguf(dir_b / "other-ocr.gguf", "paddleocr")
            self._write_minimal_gguf(dir_b / "mmproj.gguf", "clip")
            rc_auto, _, err_auto = run_disc(w)
            self.assertEqual(rc_auto, 1)
            self.assertIn("ambiguous", err_auto)

            for pre in ({"MODEL_OCR": m_a}, {"MMPROJ_OCR": mm_a}, {"MODEL_OCR": m_a, "MMPROJ_OCR": mm_a}):
                rc, out_m, err = run_disc(w, **pre)
                self.assertEqual(rc, 0, (pre, err))
                self.assertEqual((out_m["MODEL_OCR"], out_m["MMPROJ_OCR"]), (str(m_a), str(mm_a)), pre)

            # Missing partner in explicit anchor directory must fail cleanly
            dir_c = w / "C"
            dir_c.mkdir()
            m_c = dir_c / "orphan-ocr.gguf"
            self._write_minimal_gguf(m_c, "paddleocr")
            rc_miss, _, err_miss = run_disc(w, MODEL_OCR=m_c)
            self.assertEqual(rc_miss, 1, err_miss)

            # Same-directory multi-version OCR pairing must never cross-pair sibling versions
            # on first-token match in either direction (forward --model-ocr or reverse --mmproj-ocr).
            def run_same_dir_case(label, layout, role, anchor):
                d = w / f"multi_{label}"
                d.mkdir()
                fmap = {
                    "a": d / "paddleocr-a.gguf",
                    "b": d / "paddleocr-b.gguf",
                    "A": d / "paddleocr-a-mmproj.gguf",
                    "B": d / "paddleocr-b-mmproj.gguf",
                    "P": d / "mmproj-paddleocr-a.gguf",
                    "H": d / "paddleocr-a-mmproj-copy.gguf",
                    "G": d / "mmproj.gguf",
                    "W": d / "vision-mmproj.gguf",
                }
                for item in layout:
                    if item == "H":
                        os.link(fmap["A"], fmap["H"])
                    else:
                        self._write_minimal_gguf(fmap[item], "clip" if item.isupper() else "paddleocr")
                pre = {role: fmap[anchor]} if anchor else {}
                return run_disc(d, **pre), fmap

            # Sole mmproj belongs to sibling B -> explicit --model-ocr A must fail
            (rc_x1, _, err_x1), _ = run_same_dir_case("sole_mm_other", "abB", "MODEL_OCR", "a")
            self.assertEqual(rc_x1, 1, err_x1)
            self.assertIn("explicit", err_x1)

            # Sole main belongs to sibling A -> explicit --mmproj-ocr B must fail
            (rc_x2, _, err_x2), _ = run_same_dir_case("sole_main_other", "aAB", "MMPROJ_OCR", "B")
            self.assertEqual(rc_x2, 1, err_x2)
            self.assertIn("explicit", err_x2)

            # Complete sibling B selected via explicit --mmproj-ocr B -> pairs bB
            (rc_x3, out_x3, err_x3), f_x3 = run_same_dir_case("complete_b", "abB", "MMPROJ_OCR", "B")
            self.assertEqual(rc_x3, 0, err_x3)
            self.assertEqual((out_x3["MODEL_OCR"], out_x3["MMPROJ_OCR"]), (str(f_x3["b"]), str(f_x3["B"])))

            # Both complete pairs in same dir: auto refuses ambiguity; single-sided explicit resolves exact pair symmetrically
            (rc_x4, _, err_x4), _ = run_same_dir_case("both_auto", "abAB", "auto", None)
            self.assertEqual(rc_x4, 1, err_x4)
            self.assertIn("ambiguous", err_x4)

            (rc_x5, out_x5, err_x5), f_x5 = run_same_dir_case("both_main", "abAB", "MODEL_OCR", "a")
            self.assertEqual(rc_x5, 0, err_x5)
            self.assertEqual((out_x5["MODEL_OCR"], out_x5["MMPROJ_OCR"]), (str(f_x5["a"]), str(f_x5["A"])))

            (rc_x6, out_x6, err_x6), f_x6 = run_same_dir_case("both_proj", "abAB", "MMPROJ_OCR", "A")
            self.assertEqual(rc_x6, 0, err_x6)
            self.assertEqual((out_x6["MODEL_OCR"], out_x6["MMPROJ_OCR"]), (str(f_x6["a"]), str(f_x6["A"])))

            # Hardlink dedup, unique generic mmproj, competing-sibling generic refusal, other-family refusal, prefix form
            (rc_x7, out_x7, err_x7), f_x7 = run_same_dir_case("hardlink", "aAH", "MODEL_OCR", "a")
            self.assertEqual(rc_x7, 0, err_x7)
            self.assertTrue(os.path.samefile(out_x7["MMPROJ_OCR"], f_x7["A"]))

            (rc_x8, out_x8, err_x8), f_x8 = run_same_dir_case("generic_ok", "aG", "MODEL_OCR", "a")
            self.assertEqual(rc_x8, 0, err_x8)
            self.assertEqual((out_x8["MODEL_OCR"], out_x8["MMPROJ_OCR"]), (str(f_x8["a"]), str(f_x8["G"])))

            (rc_x9, _, err_x9), _ = run_same_dir_case("generic_sibling_conflict", "abG", "MODEL_OCR", "a")
            self.assertEqual(rc_x9, 1, err_x9)

            (rc_x10, _, err_x10), _ = run_same_dir_case("other_family", "aW", "MODEL_OCR", "a")
            self.assertEqual(rc_x10, 1, err_x10)
            self.assertIn("explicit", err_x10)

            (rc_x11, out_x11, err_x11), f_x11 = run_same_dir_case("prefix_main", "abP", "MODEL_OCR", "a")
            self.assertEqual(rc_x11, 0, err_x11)
            self.assertEqual((out_x11["MODEL_OCR"], out_x11["MMPROJ_OCR"]), (str(f_x11["a"]), str(f_x11["P"])))

            (rc_x12, out_x12, err_x12), f_x12 = run_same_dir_case("prefix_proj", "abP", "MMPROJ_OCR", "P")
            self.assertEqual(rc_x12, 0, err_x12)
            self.assertEqual((out_x12["MODEL_OCR"], out_x12["MMPROJ_OCR"]), (str(f_x12["a"]), str(f_x12["P"])))

            # Multi-segment quantization suffixes (e.g. Q4_K_M, Q5_K_S, IQ4_XS) must pair in both
            # directions while still refusing cross-version mismatches.
            def run_custom_ocr_dir(tag, mains, projs, explicit_key=None, explicit_name=None):
                sub = w / f"multi_quant_{tag}"
                sub.mkdir()
                created = {}
                for nm in mains:
                    p = sub / f"{nm}.gguf"
                    self._write_minimal_gguf(p, "paddleocr")
                    created[nm] = p
                for nm in projs:
                    p = sub / f"{nm}.gguf"
                    self._write_minimal_gguf(p, "clip")
                    created[nm] = p
                kw = {explicit_key: created[explicit_name]} if explicit_key else {}
                return run_disc(sub, **kw), created

            for qtag in ("Q4_K_M", "Q5_K_S", "IQ4_XS"):
                m_nm = f"PaddleOCR-VL-1.8-{qtag}"
                for p_nm in ("PaddleOCR-VL-1.8-mmproj", "mmproj-PaddleOCR-VL-1.8-f16"):
                    for side, ename in (("MODEL_OCR", m_nm), ("MMPROJ_OCR", p_nm)):
                        (rc_q, out_q, err_q), created = run_custom_ocr_dir(
                            f"{qtag}_{p_nm}_{side}", [m_nm], [p_nm], side, ename
                        )
                        self.assertEqual(rc_q, 0, (qtag, p_nm, side, err_q))
                        self.assertEqual(
                            (out_q["MODEL_OCR"], out_q["MMPROJ_OCR"]),
                            (str(created[m_nm]), str(created[p_nm])),
                        )

            # Cross-version mismatch with multi-segment quant suffix must still be rejected.
            (rc_xv, _, err_xv), _ = run_custom_ocr_dir(
                "cross_ver_q4km",
                ["PaddleOCR-VL-1.8-Q4_K_M"],
                ["PaddleOCR-VL-1.80-mmproj"],
                "MODEL_OCR",
                "PaddleOCR-VL-1.8-Q4_K_M",
            )
            self.assertEqual(rc_xv, 1, err_xv)

        # 3. Full-line exact equation matching in OCR formula gate (no substring false positives).
        py_ocr = self._extract_heredoc("PY_OCR")
        with tempfile.TemporaryDirectory(dir=".") as root:
            w = Path(root).resolve()
            err_f = w / "ocr.err"
            err_f.write_text("")
            out_f = w / "ocr.out"
            formula_cases = [
                ("A+B=C", True),
                ("E=MC^2", True),
                (r"\[\begin{aligned}A+B&=C\\E&=MC2\end{aligned}\]", True),
                (r"\begin{align*}A + B & = C \\ E & = m c^{2} \end{align*}", True),
                ("A+B=C+1", False),
                ("E=MC^{20}", False),
                ("XA+B=CY", False),
                (r"\[\begin{aligned}A+B&=C+1\\E&=MC20\end{aligned}\]", False),
                ("E = m * c^2 + A + B", False),
            ]
            for text_val, expect_pass in formula_cases:
                out_f.write_text(text_val + "\n")
                r = subprocess.run([sys.executable, "-c", py_ocr, "formula", str(out_f), str(err_f), "0"],
                                   capture_output=True, text=True, timeout=15, check=False)
                self.assertEqual(r.returncode == 0, expect_pass, (text_val, r.stdout, r.stderr))

        # 4. Per-event Omni full-duplex input_id correlation (rejects anonymous audio/listen/done
        #    even after a correlated metrics/audio/text event).
        duplex_block = src[src.index("duplex_case_dir = "):src.index("# 3. 540x960 Multi-Slice Vision Gate")]
        pcm = base64.b64encode(struct.pack("<4800f", *([0.125, -0.125] * 2400))).decode()
        event_cases = [
            ("text", "current", "done", "current", True),
            ("audio", "current", "done", "current", True),
            ("audio", "old", "listen", "current", True),
            ("audio", "unknown", "listen", "current", False),
            ("audio", "old", "listen", "missing", False),
            ("audio", "missing", "listen", "current", False),
            ("audio", "current", "done", "missing", False),
            ("text", "current", "done", "missing", False),
            ("metrics", "current", "listen", "missing", False),
            ("text", "current", "done", "old", False),
        ]
        for lead, first_id, final_ev, last_id, expect_ok in event_cases:
            class _EvtClk:
                t = 0.0
                def __init__(self):
                    self.sent = []
                    self.echoed = False
                def monotonic(self):
                    return self.t
                def sleep(self, dt):
                    self.t += dt
                def event(self):
                    self.t += 0.01
                    num = len(self.sent)
                    now = self.sent[-1]
                    if num == 1:
                        return {"type": "response.done", "input_id": now, "text": "hello"}
                    if num != 2:
                        return {"type": "response.output.delta", "kind": "listen", "input_id": now}
                    if not self.echoed:
                        self.echoed = True
                        if lead == "metrics":
                            ev = {"type": "response.unit.metrics"}
                        elif lead == "text":
                            ev = {"type": "response.output.delta", "kind": "text", "text": "OK"}
                        else:
                            ev = {"type": "response.output.delta", "kind": "audio", "audio": pcm}
                        ident = {"current": now, "old": self.sent[0], "missing": None, "unknown": "other-unit"}[first_id]
                    else:
                        if final_ev == "listen":
                            ev = {"type": "response.output.delta", "kind": "listen"}
                        else:
                            ev = {"type": "response.done", "text": "OK"}
                        ident = {"current": now, "missing": None, "old": self.sent[0]}[last_id]
                    if ident is not None:
                        ev["input_id"] = ident
                    return ev
            clk = _EvtClk()
            class _EvtWS:
                def send_json(self, d):
                    clk.sent.append(d["input"]["input_id"])
                def recv_json(self, timeout):
                    return clk.event()
                def close(self):
                    pass
            ns = dict(os=os, sys=sys, base64=base64, sid="mock", assets_dir="", time=clk, ws=_EvtWS(),
                      fallback_wav="", fallback_img=os.devnull, wav_to_f32_b64=lambda _: pcm,
                      close_session=lambda _: None, unit5_max_ms=880.0)
            if expect_ok:
                exec(duplex_block, ns)  # noqa: S102
                self.assertEqual(ns["unit5_ms"], 10.0)
            else:
                with self.assertRaises(SystemExit) as ctx_err:
                    exec(duplex_block, ns)  # noqa: S102
                self.assertIn("input_id", str(ctx_err.exception))


if __name__ == "__main__":
    unittest.main()
