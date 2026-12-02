#!/usr/bin/env python3
"""Sample the isolated conformance process after synchronized resource retirement."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--max-growth-mib", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("target/mx-memory"))
    args = parser.parse_args()
    if not 8 <= args.rounds <= 4096:
        parser.error("rounds must be between 8 and 4096")
    args.output.mkdir(parents=True, exist_ok=True)
    cmd = ["cargo", "test", "-p", "mx", "--test", "conformance",
           "--no-run", "--message-format=json"]
    if args.release:
        cmd.append("--release")
    build = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    binaries = []
    for line in build.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact" and message.get("executable"):
            if message["target"]["name"] == "conformance":
                binaries.append(message["executable"])
    if len(binaries) != 1:
        raise RuntimeError("expected exactly one conformance executable")
    env = dict(os.environ, MX_MEMORY_ROUNDS=str(args.rounds), MX_MEMORY_SAMPLE="1")
    samples = []
    with (args.output / "memory.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen([binaries[0], "--exact", "memory_stress_repeated_uploads",
                               "--nocapture", "--test-threads=1"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", env=env) as proc:
            process = psutil.Process(proc.pid)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
                if "MX_MEMORY_CHECKPOINT " in line:
                    checkpoint = line.split("MX_MEMORY_CHECKPOINT ", 1)[1].strip()
                    rss = process.memory_info().rss
                    samples.append({"round": int(checkpoint.split("/")[0]), "rss_bytes": rss})
            code = proc.wait()
    # Ignore the first half of the run as warmup. Fail only on substantial
    # sustained growth across the remaining checkpoints, not a single peak.
    tail = [s["rss_bytes"] for s in samples if s["round"] >= args.rounds / 2]
    growth = tail[-1] - tail[0] if len(tail) >= 4 else None
    sustained = (growth is not None and growth > args.max_growth_mib * 1024**2
                 and min(tail[-2:]) > tail[0] + args.max_growth_mib * 1024**2)
    passed = code == 0 and len(tail) >= 4 and not sustained
    report = {"backend": env.get("MX_BACKENDS"), "rounds": args.rounds,
              "samples": samples, "post_warmup_growth_bytes": growth,
              "threshold_mib": args.max_growth_mib, "sustained_growth": sustained,
              "returncode": code, "passed": passed,
              "note": "Process RSS is not dedicated VRAM; heap slots are checked by Rust."}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
