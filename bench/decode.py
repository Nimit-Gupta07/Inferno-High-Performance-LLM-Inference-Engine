"""Replay the public prompts in one loaded process. Timing excludes trace I/O."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def request(process, body):
    process.stdin.write(json.dumps(body) + "\n")
    process.stdin.flush()
    result = json.loads(process.stdout.readline())
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts/smollm2-fp32")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cache", nargs="+", choices=("off", "kv"), default=["off", "kv"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1])
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    reference = json.loads((ROOT / "tests/reference/smollm2.json").read_text())
    modes = [(cache, count) for cache in args.cache for count in args.threads]
    if len(set(modes)) != len(modes):
        parser.error("duplicate cache or thread setting")
    with subprocess.Popen([args.executable.resolve(), args.weights], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as process:
        for cache, count in modes:
            request(process, dict(input_ids=[504], max_new_tokens=2, cache=cache, threads=count))
        for name, case in reference["cases"].items():
            samples = {mode: [] for mode in modes}
            for i in range(args.runs):
                for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
                    cache, count = mode
                    result = request(process, dict(input_ids=case["input_ids"], cache=cache, threads=count,
                                     max_new_tokens=reference["settings"]["max_new_tokens"]))
                    if ((result["cache"], result["threads"]) != mode
                            or result["generated_ids"] != case["generated_ids"]
                            or result["stop_reason"] != case["stop_reason"]):
                        raise RuntimeError(f"{name} {mode}: output mismatch")
                    samples[mode].append(result)
                    print(json.dumps(dict(case=name, trial=i + 1, **result)), flush=True)
            for mode, rows in samples.items():
                ttft = statistics.median(r["ttft_ms"] for r in rows)
                decode = statistics.median(r["decode_ms"] for r in rows)
                total = statistics.median(r["ttft_ms"] + r["decode_ms"] for r in rows)
                rate = 1000 * (len(case["generated_ids"]) - 1) / decode
                print(f"{name} {mode}: median total {total:.2f} ms, TTFT {ttft:.2f} ms, decode {decode:.2f} ms, "
                      f"{rate:.2f} tokens/s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
