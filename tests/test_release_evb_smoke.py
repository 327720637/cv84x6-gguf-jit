"""Exercise G7 failure modes without a board or elevated privileges."""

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
    def rejected(self, script, *args):
        result = subprocess.run(["bash", script, *args], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertNotIn("PASSED", result.stdout)
        return result.stdout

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


if __name__ == "__main__":
    unittest.main()
