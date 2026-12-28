"""Optional real-weight regression. No Python ML packages or network required."""
import argparse
import math
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KV_BYTES = 46080


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def run(command, requests):
    output = subprocess.check_output(command, input="".join(json.dumps(r) + "\n" for r in requests),
                                     text=True, timeout=300)
    responses = [json.loads(line) for line in output.splitlines()]
    check(len(responses) == len(requests), "one response required per input")
    return responses


def counts(request, response):
    n = len(request["input_ids"])
    steps = len(response["generated_ids"])
    cached = request.get("cache", "off") == "kv"
    live = n + steps - 1 if cached else 0
    capacity = n + request["max_new_tokens"] - 1 if cached else 0
    evaluated = live if cached else n * steps + steps * (steps - 1) // 2
    expected = dict(prompt_tokens=n, reused_tokens=0, cache=request.get("cache", "off"),
                    threads=request.get("threads", 1),
                    evaluated_tokens=evaluated, kv_tokens=live, kv_bytes=KV_BYTES * live,
                    kv_capacity_bytes=KV_BYTES * capacity)
    for field, value in expected.items():
        check(response[field] == value, f"{field}: expected {value}, got {response[field]}")


def trace(command, request):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.f32"
        response, = run([*command, "--trace", path], [request])
        counts(request, response)
        data = path.read_bytes()
    size = 31 * len(request["input_ids"]) * 576 + len(response["generated_ids"]) * 49152
    check(len(data) == size * 4, "incomplete trace")
    return response, data


def check_simd(command, request, scalar, baseline):
    threads = min(4, scalar["max_threads"])
    result, data = trace(command, dict(request, simd=True, threads=threads))
    check(result["simd"] == scalar["avx2_available"], "incorrect SIMD dispatch")
    check(not scalar["simd"], "SIMD must be opt-in")
    for field in ("generated_ids", "stop_reason", "precision", "kv_bytes"):
        check(result[field] == scalar[field], f"SIMD changed {field}")
    if data != baseline:
        check(result["simd"], "fallback changed scalar trace")
        for i, (actual, wanted) in enumerate(zip(memoryview(data).cast("f"),
                                                 memoryview(baseline).cast("f"))):
            check(math.isfinite(actual) and abs(actual - wanted) <= 1e-4 * (1 + abs(wanted)),
                  f"SIMD trace differs at {i}: {actual} vs {wanted}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    command = [args.executable.resolve(), args.weights]
    reference = json.loads((ROOT / "tests/reference/smollm2.json").read_text())
    for name, case in reference["cases"].items():
        request = dict(input_ids=case["input_ids"], max_new_tokens=8, cache="off")
        full, baseline = trace(command, request)
        check(full["generated_ids"] == case["generated_ids"], f"{name}: reference IDs")
        check(full["stop_reason"] == case["stop_reason"], f"{name}: reference stop")
        # Give the EOS case spare capacity to catch incorrect live-byte counts.
        limit = 12 if case["stop_reason"] == "eos" else 8
        cached, actual = trace(command, dict(request, cache="kv", max_new_tokens=limit))
        check(cached["generated_ids"] == full["generated_ids"], f"{name}: cached IDs")
        check(cached["stop_reason"] == full["stop_reason"], f"{name}: cached stop")
        check(actual == baseline, f"{name}: prompt states or per-step logits changed")
        check_simd(command, dict(request, cache="kv", max_new_tokens=limit), cached, actual)
        if full["max_threads"] > 1:
            threads = min(4, full["max_threads"])
            parallel, threaded = trace(command, dict(request, cache="kv", threads=threads))
            check(parallel["generated_ids"] == full["generated_ids"], f"{name}: threaded IDs")
            check(parallel["stop_reason"] == full["stop_reason"], f"{name}: threaded stop")
            check(threaded == baseline, f"{name}: threaded states or logits changed")
        print(f"{name}: identical prompt states, logits, IDs and stop", flush=True)

    a = dict(input_ids=[504], max_new_tokens=3, cache="kv")
    b = dict(input_ids=[314, 314, 314], max_new_tokens=1, cache="kv")
    invalid = [dict(a, simd="on"), dict(a, cache="unknown"), dict(a, input_ids=[]), dict(a, input_ids=[49152]),
               dict(a, max_new_tokens=8192), dict(a, threads=0), dict(a, threads=1.5)]
    valid = [a, b, a, dict(input_ids=a["input_ids"], max_new_tokens=3)]
    replies = run(command, [a, *invalid, *valid[1:]])
    check(all("error" in r for r in replies[1:1 + len(invalid)]), "invalid request accepted")
    results = [replies[0], *replies[1 + len(invalid):]]
    for request, result in zip(valid, results):
        counts(request, result)
    check(results[0]["generated_ids"] == results[2]["generated_ids"]
          == results[3]["generated_ids"], "KV state escaped a request")
    check(results[1]["decode_ms"] == 0, "one-token request has a decode phase")
    threads = min(4, results[0]["max_threads"])
    uncached = dict(valid[-1], threads=threads)
    reply, = run(command, [uncached])
    counts(uncached, reply)
    check(reply["generated_ids"] == results[0]["generated_ids"], "threaded uncached IDs")


if __name__ == "__main__":
    main()
