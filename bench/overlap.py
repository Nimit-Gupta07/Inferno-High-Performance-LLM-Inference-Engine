"""Small controlled eviction traces. Emit one JSON record per replay."""
import argparse
import json
from pathlib import Path
import subprocess

from decode import ROOT, request

PROMPTS = {
    "A": [1, 2, 3, 4, 5, 6],
    "B": [1, 2, 3, 4, 5, 7],
    "C": [8, 9, 10, 11, 12, 13],
    "D": [20, 21, 22, 23, 24, 25],
}
POLICIES = ("fifo", "lru", "lfu", "overlap")
BUDGET = 1_450_000  # three six-token snapshots


def replay(args, policy, trial):
    command = [args.executable.resolve(), args.weights, "--prefix-policy", policy,
               "--prefix-bytes", str(BUDGET)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as process:
        def generate(key, cache):
            return request(process, dict(input_ids=PROMPTS[key], max_new_tokens=1,
                                         cache=cache, threads=args.threads, simd=True))

        # Warm the model and obtain an independent KV-only answer for each prompt.
        controls = {key: generate(key, "kv") for key in PROMPTS}
        for trace in ("CABDC", "CABDB"):
            request(process, {"clear_prefix": True})
            rows = []
            for key in trace:
                row = generate(key, "prefix")
                if any(row[k] != controls[key][k] for k in ("generated_ids", "stop_reason")):
                    raise RuntimeError(f"{policy} {trace} {key}: KV output mismatch")
                if (row["prefix_policy"] != policy or row["prefix_bytes"] > BUDGET
                        or row["prefix_stats"]["peak_bytes"] > BUDGET):
                    raise RuntimeError(f"{policy} {trace}: policy or budget mismatch")
                rows.append(row)
            if rows[2]["prefix_entries"] != 3 or rows[3]["evictions"] != 1:
                raise RuntimeError("trace requires exactly three slots")
            print(json.dumps(dict(trial=trial, policy=policy, trace=trace,
                                  precision=row["precision"], threads=row["threads"],
                                  simd=row["simd"], budget_bytes=BUDGET,
                                  reused=[r["reused_tokens"] for r in rows],
                                  ttft_ms=[r["ttft_ms"] for r in rows],
                                  admission_ms=[r["admission_ms"] for r in rows],
                                  evictions=row["prefix_stats"]["evictions"],
                                  peak_bytes=row["prefix_stats"]["peak_bytes"])), flush=True)
    if process.returncode:
        raise RuntimeError(f"engine exited with {process.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts/smollm2-int8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 1:
        parser.error("runs and threads must be positive")
    for i in range(args.runs):
        start = i % len(POLICIES)
        for policy in POLICIES[start:] + POLICIES[:start]:
            replay(args, policy, i + 1)


if __name__ == "__main__":
    main()
