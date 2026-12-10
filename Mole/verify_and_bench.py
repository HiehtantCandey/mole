import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CPU_EXE = ROOT / "mole.exe"
GPU_EXE = ROOT / "mole_gpu.exe"

MATCH_RE = re.compile(r"\[+\+\]\s*MATCH\s*\((md5|sha1|sha256)\):\s*(\S+)")
GPU_RATE_RE = re.compile(r"wall\s+([\d.]+)s\s+\[([\d.]+)\s+MH/s\],\s+GPU kernel\s+([\d.]+)s\s+\[([\d.]+)\s+MH/s\]")
CPU_RATE_RE = re.compile(r"tried,\s+([\d.]+)s,\s+([\d.]+)\s+MH/s")


def py_hash(algo: str, text: str) -> str:
    return hashlib.new(algo, text.encode("utf-8")).hexdigest()


def run_cmd(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def verify_case(exe: Path, name: str, algo: str, secret: str, args: list[str]):
    digest = py_hash(algo, secret)
    cmd = [str(exe), "--algo", algo, "--hash", digest, *args]
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        raise AssertionError(
            f"[{exe.name}] {name} failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        )
    m = MATCH_RE.search(out)
    if not m:
        raise AssertionError(f"[{exe.name}] {name} missing MATCH line:\n{out}")
    recovered_algo, recovered = m.group(1), m.group(2)
    assert recovered_algo == algo, f"algo mismatch: {recovered_algo} != {algo}"
    assert recovered == secret, f"candidate mismatch: {recovered!r} != {secret!r}"
    # Independent verification via Python hashlib
    independent_digest = py_hash(algo, recovered)
    assert independent_digest == digest, (
        f"hashlib check failed for {recovered!r}: {independent_digest} != {digest}"
    )
    print(f"  [PASS] {exe.name:12s} | {algo:6s} | {name:28s} -> {recovered!r} (hashlib OK)")


def main():
    test_cases = [
        ("numeric_range", "md5", "sameer17", ["-p", "sameer1-31", "--live"]),
        ("numeric_range", "sha1", "sameer17", ["-p", "sameer1-31", "--live"]),
        ("numeric_range", "sha256", "sameer17", ["-p", "sameer1-31", "--live"]),
        ("hybrid_alpha_num", "md5", "AXS13", ["--alpha", "AAA-ZZZ", "--num", "1-20", "--live"]),
        ("hybrid_alpha_num", "sha1", "AXS13", ["--alpha", "AAA-ZZZ", "--num", "1-20", "--live"]),
        ("hybrid_alpha_num", "sha256", "AXS13", ["--alpha", "AAA-ZZZ", "--num", "1-20", "--live"]),
        ("mask_upper_digit_sym", "md5", "A7!z", ["--mask", "?u?d?s?l", "--live"]),
        ("mask_custom_charset", "sha1", "F3_9", ["--mask", "?c?d_?d", "--charset", "A-F", "--live"]),
        ("mask_mixed", "sha256", "AXS13", ["--mask", "A?u?u1?d", "--live"]),
        ("len_charset", "sha256", "sameer9a", ["-p", "sameer", "--len", "1-2", "--live"]),
        ("two_block_60bytes", "md5", ("a" * 57) + "17", ["-p", ("a" * 57) + "1-31"]),
        ("two_block_60bytes", "sha1", ("a" * 57) + "17", ["-p", ("a" * 57) + "1-31"]),
        ("two_block_60bytes", "sha256", ("a" * 57) + "17", ["-p", ("a" * 57) + "1-31"]),
    ]

    print("=== Independent Python hashlib Verification ===")
    for name, algo, secret, args in test_cases:
        verify_case(CPU_EXE, name, algo, secret, args)
        verify_case(GPU_EXE, name, algo, secret, args)

    print("\n=== Live Progress & ETA Check (GPU multi-batch) ===")
    eta_hash = py_hash("sha256", "not_in_range_at_all")
    rc, out, err = run_cmd([
        str(GPU_EXE), "--algo", "sha256", "--alpha", "AAA-ZZZ", "--num", "1-2000",
        "--hash", eta_hash, "--batch", "4000000", "--live"
    ])
    print(out.strip())
    assert rc == 1, f"expected no match (rc=1), got {rc}"

    print("\n=== Performance Comparison: CPU vs GPU (1,757,600 candidates: AAA1..ZZZ100) ===")
    print(f"{'Algo':<8} | {'CPU Time':>10} | {'CPU MH/s':>10} | {'GPU Wall':>10} | {'GPU Kernel':>10} | {'GPU MH/s':>10} | {'Speedup (Kernel)':>16}")
    print("-" * 92)
    for algo in ("md5", "sha1", "sha256"):
        # Unmatched hash so both test the exact same full space (1,757,600)
        miss_hash = py_hash(algo, "__impossible_target__")
        args = ["--algo", algo, "--alpha", "AAA-ZZZ", "--num", "1-100", "--hash", miss_hash]

        _, cpu_out, _ = run_cmd([str(CPU_EXE), *args])
        cm = CPU_RATE_RE.search(cpu_out)
        if not cm:
            raise AssertionError(f"Could not parse CPU output:\n{cpu_out}")
        cpu_t, cpu_mhps = float(cm.group(1)), float(cm.group(2))

        _, gpu_out, _ = run_cmd([str(GPU_EXE), *args])
        gm = GPU_RATE_RE.search(gpu_out)
        if not gm:
            raise AssertionError(f"Could not parse GPU output:\n{gpu_out}")
        gpu_wall, _, gpu_kern, gpu_mhps = (
            float(gm.group(1)), float(gm.group(2)), float(gm.group(3)), float(gm.group(4))
        )
        speedup = gpu_mhps / cpu_mhps if cpu_mhps > 0 else 0.0
        print(
            f"{algo.upper():<8} | {cpu_t:>9.4f}s | {cpu_mhps:>10.2f} | "
            f"{gpu_wall:>9.4f}s | {gpu_kern:>9.4f}s | {gpu_mhps:>10.2f} | {speedup:>15.1f}x"
        )

    print("\n=== Sustained GPU Kernel Throughput (50,000,000 candidates) ===")
    for algo in ("md5", "sha1", "sha256"):
        miss_hash = py_hash(algo, "__impossible_target__")
        _, gpu_out, _ = run_cmd([
            str(GPU_EXE), "--algo", algo, "-p", "bench1-50000000", "--hash", miss_hash
        ])
        print(f"  {algo.upper():<6} -> {gpu_out.strip()}")


if __name__ == "__main__":
    main()
