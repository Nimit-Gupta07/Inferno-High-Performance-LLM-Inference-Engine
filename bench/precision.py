"""Compare weight precision on fixed FP32 histories and free-running greedy prompts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np
import psutil

from decode import ROOT, request


def trace(command, body):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.f32"
        raw = subprocess.check_output([*command, "--trace", path],
                                      input=json.dumps(body) + "\n", text=True)
        reply = json.loads(raw)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        offset = 31 * len(body["input_ids"]) * 576 * 4
        logits = np.fromfile(path, dtype="<f4", offset=offset).reshape(-1, 49152)
    if not np.isfinite(logits).all() or logits.argmax(1).tolist() != reply["generated_ids"]:
        raise RuntimeError("invalid logit trace")
    return reply, logits


def compare(commands, body, case):
    fp, baseline = trace(commands["fp32"], body)
    q, logits = trace(commands["int8"], body)
    if fp["precision"] != "fp32" or q["precision"] != "int8":
        raise RuntimeError("wrong weight format")
    if fp["generated_ids"] != case["generated_ids"] or fp["stop_reason"] != case["stop_reason"]:
        raise RuntimeError("FP32 differs from the pinned reference")
    fixed = fixed_history(commands["int8"], body, fp, q, logits)
    return dict(fp32=fp, int8=q), drift_metrics(baseline, fixed)


def fixed_history(command, body, fp, q, logits):
    # At the first mismatch the input histories are still identical. After that
    # explicitly feed the FP32 continuation, even if INT8 emitted EOS earlier.
    fixed = np.empty((len(fp["generated_ids"]), 49152), dtype=logits.dtype)
    diverged = False
    for i, token in enumerate(fp["generated_ids"]):
        if diverged:
            ids = body["input_ids"] + fp["generated_ids"][:i]
            _, row = trace(command, dict(body, input_ids=ids, max_new_tokens=1))
            fixed[i] = row[0]
        else:
            fixed[i] = logits[i]
            diverged = q["generated_ids"][i] != token
    return fixed


def drift_metrics(baseline, fixed):
    diff = np.abs(fixed.astype(np.float64) - baseline)
    return dict(
        steps=len(fixed), top1_matches=int((fixed.argmax(1) == baseline.argmax(1)).sum()),
        fixed_int8_ids=fixed.argmax(1).tolist(), mean_abs=float(diff.mean()),
        max_abs=float(diff.max()), rmse=float(np.sqrt(np.square(diff).mean())))


def measure(commands, body, expected, runs):
    samples = {key: [] for key in commands}
    with ExitStack() as stack:
        processes = {}
        for key, cmd in commands.items():
            proc = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE, text=True))
            processes[key] = proc
            request(proc, dict(body, input_ids=[504], max_new_tokens=2))
        for i in range(runs):
            for key in (list(commands) if i % 2 == 0 else reversed(commands)):
                proc = processes[key]
                out = request(proc, body)
                for field in ("precision", "generated_ids", "stop_reason", "weight_bytes"):
                    if out[field] != expected[key][field]:
                        raise RuntimeError(f"{key}: changed {field} during benchmark")
                mem = psutil.Process(proc.pid).memory_info()
                samples[key].append(dict(ttft_ms=out["ttft_ms"], decode_ms=out["decode_ms"],
                                         rss_bytes=mem.rss, peak_wset_bytes=getattr(mem, "peak_wset", None)))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    for key in ("fp32", "int8"):
        parser.add_argument("--" + key, type=Path, default=ROOT / "artifacts" / ("smollm2-" + key))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if min(args.runs, args.threads) < 1:
        parser.error("runs and threads must be positive")
    commands = {key: [args.executable.resolve(), getattr(args, key)] for key in ("fp32", "int8")}
    reference = json.loads((ROOT / "tests/reference/smollm2.json").read_text())
    for name, case in reference["cases"].items():
        body = dict(input_ids=case["input_ids"], max_new_tokens=reference["settings"]["max_new_tokens"],
                    cache="kv", threads=args.threads)
        expected, drift = compare(commands, body, case)
        samples = measure(commands, body, expected, args.runs)
        result = dict(case=name, threads=args.threads, cache="kv", fixed_history=drift)
        for key, rows in samples.items():
            info = expected[key]
            result[key] = dict(generated_ids=info["generated_ids"], stop=info["stop_reason"],
                               weight_bytes=info["weight_bytes"], kv_bytes=info["kv_bytes"],
                               median_ms=statistics.median(r["ttft_ms"] + r["decode_ms"] for r in rows),
                               samples=rows)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
