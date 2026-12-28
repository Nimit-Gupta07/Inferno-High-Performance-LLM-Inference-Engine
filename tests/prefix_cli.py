"""Replay independent JSON requests in one loaded engine process."""
import json
from pathlib import Path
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
    for result in (cold, partial, repeat, after):
        check(result["prefix_bytes"] > 0 and result["lookup_ms"] >= 0 and
              result["restore_ms"] >= 0 and result["snapshot_ms"] >= 0, "stats")


if __name__ == "__main__":
    verify(sys.argv[1:])
