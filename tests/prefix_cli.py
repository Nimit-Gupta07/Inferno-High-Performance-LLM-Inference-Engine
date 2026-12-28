"""Replay independent JSON requests in one loaded engine process."""
import json
from pathlib import Path
import subprocess
import sys

from cache import ROOT, check, run


def verify(command):
    case = json.loads((ROOT / "tests/reference/smollm2.json").read_text())["cases"]["chat"]
    ids = case["input_ids"]
    body = dict(input_ids=ids, max_new_tokens=8, cache="prefix", simd=True)
    other = dict(body, input_ids=ids[:-1] + [0], max_new_tokens=1)
    cold, invalid, partial, control, repeat, reset, after = run(command, [
        body, dict(body, input_ids=ids + [-1]), other, dict(other, cache="kv"), body,
        {"clear_prefix": True}, dict(body, max_new_tokens=1),
    ])
    check(cold["reused_tokens"] == 0 and cold["snapshot_saved"], "initial admission")
    check("error" in invalid, "invalid suffix accepted")
    check(partial["reused_tokens"] == len(ids) - 1 and partial["evaluated_tokens"] == 1,
          "partial match")
    check(control["reused_tokens"] == 0 and control["evaluated_tokens"] == len(ids),
          "ordinary KV mode consulted prefix cache")
    check(partial["generated_ids"] == control["generated_ids"], "suffix output")
    check(repeat["reused_tokens"] == len(ids) and repeat["prefix_entries"] == 2,
          "older exact match")
    check(repeat["evaluated_tokens"] == len(repeat["generated_ids"]) - 1, "exact compute")
    check(repeat["generated_ids"] == cold["generated_ids"] == case["generated_ids"] and
          repeat["stop_reason"] == cold["stop_reason"] == "eos", "EOS parity")
    check(reset == {"prefix_entries": 0, "prefix_bytes": 0}, "reset response")
    check(after["reused_tokens"] == 0 and after["prefix_entries"] == 1, "reset failed")
    check(repeat["prefix_policy"] == "lru", "unexpected default")
    check(repeat["prefix_stats"]["hits"] == 2 and repeat["prefix_stats"]["misses"] == 1,
          "partial or invalid request accounting")
    check(after["prefix_stats"]["hits"] == 0 and after["prefix_stats"]["misses"] == 1,
          "counter reset")
    for result in (cold, partial, repeat, after):
        check(result["prefix_bytes"] > 0 and result["lookup_ms"] >= 0 and
              result["restore_ms"] >= 0 and result["snapshot_ms"] >= 0, "stats")


def policies(command):
    def prompt(token):
        return dict(input_ids=[token], max_new_tokens=1, cache="prefix", simd=True)

    # All four policies see A B A C A. Only FIFO evicts A on the fourth request.
    requests = [prompt(i) for i in (11, 22, 11, 33, 11)]
    for policy in ("fifo", "lru", "lfu", "overlap"):
        replies = run([*command, "--prefix-policy", policy, "--prefix-bytes", "500000"], requests)
        for i, result in enumerate(replies):
            stats = result["prefix_stats"]
            check(result["prefix_policy"] == policy, "wrong active policy")
            check(stats["hits"] + stats["misses"] == i + 1, "request counts")
            total = sum(stats[key] for key in ("kv_bytes", "token_bytes", "logit_bytes", "metadata_bytes"))
            check(total == result["prefix_bytes"] <= stats["peak_bytes"] <= stats["budget_bytes"]
                  == 500000, "retained bytes")
        check(replies[3]["evictions"] == 1, "forced eviction")
        check(replies[4]["reused_tokens"] == int(policy != "fifo"), "wrong victim")
        check(replies[4]["prefix_stats"]["evictions"] == (2 if policy == "fifo" else 1),
              "cumulative evictions")
        check(replies[4]["generated_ids"] == replies[0]["generated_ids"], "changed output")
    for options in (["--prefix-policy", "unknown"], ["--prefix-bytes", "-1"],
                    ["--prefix-policy", "lru", "--prefix-policy", "lfu"]):
        result = subprocess.run([*command, *options], input="", text=True, capture_output=True)
        check(result.returncode != 0, "invalid configuration accepted")


if __name__ == "__main__":
    verify(sys.argv[1:])
    policies(sys.argv[1:])
