"""Compare eight CPU configurations on both pinned prompts. Emit one JSON line per case and mode."""
import argparse
from itertools import product
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import psutil

from decode import ROOT, request
from precision import drift_metrics, fixed_history, trace


def validate(out, mode, expected):
    for key, value in mode.items():
        if out[key] != value:
            raise RuntimeError(f"{key}: requested {value}, received {out[key]}")
    for key in ("generated_ids", "stop_reason"):
        if out[key] != expected[key]:
            raise RuntimeError(f"{mode}: {key} changed from same-precision scalar baseline")


def compare(command, body, mode, case, baselines):
    out, logits = trace(command, body)
    precision = mode["precision"]
    if precision not in baselines:
        if mode["simd"] or mode["threads"] != 1:
            raise RuntimeError("scalar reference must run first")
        baselines[precision] = out, logits
    scalar, original = baselines[precision]
    validate(out, mode, case if precision == "fp32" else scalar)
    if not np.allclose(logits, original, atol=1e-4, rtol=1e-4):
        raise RuntimeError("logits outside same-precision scalar tolerance")
    fp, reference = baselines["fp32"]
    forced = fixed_history(command, body, fp, out, logits)
    stats = drift_metrics(reference, forced)
    stats["fixed_ids"] = stats.pop("fixed_int8_ids")
    stats["max_vs_same_precision"] = float(np.abs(logits - original).max())
    return out, stats


def benchmark(command, mode, cases, limit, runs, baselines):
    settings = dict(cache=mode["cache"], threads=mode["threads"], simd=mode["simd"])
    bodies = {name: dict(settings, input_ids=case["input_ids"], max_new_tokens=limit)
              for name, case in cases.items()}
    results = {}
    for name, case in cases.items():
        expected, drift = compare(command, bodies[name], mode, case, baselines[name])
        results[name] = dict(case=name, **mode, drift=drift, samples=[],
                             **{key: expected[key] for key in ("generated_ids", "stop_reason",
                                "prompt_tokens", "weight_bytes", "kv_bytes")})
    # A new process isolates the working-set high-water mark for each mode.
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        monitor = psutil.Process(proc.pid)
        request(proc, dict(settings, input_ids=[504], max_new_tokens=2))
        for i in range(runs):
            for name in (list(cases) if i % 2 == 0 else reversed(cases)):
                out = request(proc, bodies[name])
                record = results[name]
                validate(out, mode, record)
                if len(out["generated_ids"]) != limit:
                    raise RuntimeError("unequal output lengths invalidate this timing comparison")
                record["samples"].append(dict(ttft_ms=out["ttft_ms"], decode_ms=out["decode_ms"],
                                              prefill_ms=out["prefill_ms"], rss_bytes=monitor.memory_info().rss))
        peak = getattr(monitor.memory_info(), "peak_wset", None)
    for record in results.values():
        samples = record["samples"]
        record["mode_peak_wset_bytes"] = peak
        record["median_ms"] = statistics.median(r["ttft_ms"] + r["decode_ms"] for r in samples)
        record["median_ttft_ms"] = statistics.median(r["ttft_ms"] for r in samples)
        record["decode_tps"] = 1000 * (limit - 1) / statistics.median(r["decode_ms"] for r in samples)
        record["prefill_tps"] = 1000 * record["prompt_tokens"] / statistics.median(
            r["prefill_ms"] for r in samples)
        print(json.dumps(record, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    for key in ("fp32", "int8"):
        parser.add_argument("--" + key, type=Path, default=ROOT / "artifacts" / ("smollm2-" + key))
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 2:
        parser.error("need positive runs and at least two threads")
    reference = json.loads((ROOT / "tests/reference/smollm2.json").read_text())
    cases = reference["cases"]
    baselines = {name: {} for name in cases}
    for simd, threads, precision in product((False, True), (1, args.threads), ("fp32", "int8")):
        mode = dict(precision=precision, simd=simd, threads=threads, cache="kv")
        command = [args.executable.resolve(), getattr(args, precision)]
        print(f"Testing {mode}", file=sys.stderr, flush=True)
        benchmark(command, mode, cases, reference["settings"]["max_new_tokens"], args.runs, baselines)


if __name__ == "__main__":
    main()
