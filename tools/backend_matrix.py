#!/usr/bin/env python3
"""Run mX conformance separately on each graphics API, with auditable results.

A missing backend is a failure, never a pass. Use --hardware on actual GPU
machines; hosted software-renderer runs are useful for correctness, not speed.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

CASES = {
    "dx11": ("dx11", {}),
    "dx12": ("dx12", {}),
    "vulkan": ("vulkan", {}),
    "gles": ("gl", {"MX_GL_API": "es"}),
    "gl": ("gl", {"MX_GL_API": "desktop"}),
    "metal": ("metal", {}),
    "metal2": ("metal", {"MX_METAL_BOUND": "1", "MX_TEST_EXPECT_TIER": "bound"}),
}
DEFAULTS = {
    "Windows": ["dx11", "dx12", "vulkan", "gles", "gl"],
    "Linux": ["vulkan", "gles", "gl"],
    "Darwin": ["metal", "metal2"],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append",
                        help="repeat to test multiple APIs; default: host matrix")
    parser.add_argument("--hardware", action="store_true",
                        help="reject CPU/virtual adapters")
    parser.add_argument("--native-bindless", action="store_true",
                        help="require a native bindless tier, not lowered bindings")
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("target/mx-backend-matrix"))
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = args.case or DEFAULTS.get(platform.system(), [])
    if not cases:
        parser.error("unsupported host; specify --case on a supported host")
    if args.native_bindless and any(c in {"dx11", "gl", "gles", "metal2"} for c in cases):
        parser.error("these cases use conventional or lowered bindings")
    results = []
    for case in cases:
        backend, extra = CASES[case]
        env = os.environ.copy()
        for key in ("MX_BACKENDS", "MX_GL_DESKTOP", "MX_GL_API", "MX_METAL_BOUND",
                    "MX_TEST_EXPECT_BACKEND", "MX_TEST_EXPECT_TIER",
                    "MX_TEST_REQUIRE_HARDWARE"):
            env.pop(key, None)
        env.update(extra)
        env.update(MX_BACKENDS=backend, MX_TEST_EXPECT_BACKEND=backend)
        if args.hardware:
            env["MX_TEST_REQUIRE_HARDWARE"] = "1"
        if args.native_bindless:
            env["MX_TEST_EXPECT_TIER"] = "bindless"
        cmd = ["cargo", "test", "-p", "mx", "--test", "conformance"]
        if args.release:
            cmd.append("--release")
        cmd.extend(["--", "--test-threads=1", "--nocapture"])
        log = out / (case + ".log")
        start = time.monotonic()
        print(f"Running {case}: {cmd}", flush=True)
        try:
            with log.open("w", encoding="utf-8") as stream:
                proc = subprocess.run(cmd, cwd=root, env=env, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=args.timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
        except OSError as error:
            log.write_text(str(error), encoding="utf-8")
            code = 125
        data = log.read_text(encoding="utf-8", errors="replace")
        # Require positive evidence of the conventional/bindless pixel parity test.
        parity = "test standard_and_bindless_pixel_parity ..." in data and code == 0
        # libtest can interleave the adapter diagnostic between the test name and 'ok'.
        validation_errors = "mX Vulkan validation error" in data
        memory_executed = "test memory_stress_repeated_uploads ..." in data and code == 0
        profiles = {requested: effective for requested, effective in re.findall(r"mX profile verified: requested=(\w+) effective=(\w+)", data)}
        expected_accel = profiles.get("Bindless")
        profiles_ok = (expected_accel in {"Standard", "Bindless"}
                       and profiles == {"Standard": "Standard", "Auto": expected_accel, "Bindless": expected_accel}
                       and (not args.native_bindless or expected_accel == "Bindless")
                       and (case not in {"dx11", "gl", "gles", "metal2"} or expected_accel == "Standard"))
        standard_memory = "mX standard memory stress verified" in data and code == 0
        success = (code == 0 and parity and memory_executed and profiles_ok and standard_memory
                   and "mX conformance adapter:" in data and not validation_errors)
        result = {
            "case": case, "backend": backend, "passed": success,
            "returncode": code, "wall_seconds": round(time.monotonic() - start, 2),
            "hardware_required": args.hardware,
            "native_bindless_required": args.native_bindless,
            "pixel_parity_executed": parity,
            "profiles": profiles,
            "profile_validation_passed": profiles_ok,
            "native_bindless_executed": profiles.get("Bindless") == "Bindless",
            "bindless_fallback_executed": profiles.get("Bindless") == "Standard",
            "memory_stress_executed": memory_executed,
            "standard_memory_stress_executed": standard_memory,
            "validation_errors": validation_errors,
            "capability_skips": [line.strip() for line in data.splitlines()
                                 if "skipped:" in line.lower()],
            "log": str(log),
        }
        results.append(result)
        print(f"{case}: {'PASS' if success else 'FAIL'} ({log})", flush=True)
        if not success:
            print("\n".join(data.splitlines()[-150:]), flush=True)
    report = {"host": platform.platform(), "results": results}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["passed"] for r in results) else 1

if __name__ == "__main__":
    sys.exit(main())
