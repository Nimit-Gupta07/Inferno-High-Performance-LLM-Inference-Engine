"""Optional real-model parity test. Needs about 540 MB of temporary disk space."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from cache import ROOT, check, check_simd, trace

sys.path.insert(0, str(ROOT / "tools"))
from weights import write_weights


def expanded(directory):
    # Independently reconstruct a v1 model for the existing FP32 decoder.
    lines = (directory / "manifest.tsv").read_text().splitlines()
    with (directory / "weights.bin").open("rb") as src:
        for line in lines[1:]:
            name, rows, cols, offset, size, dtype, scale_offset, _ = line.split()
            rows, cols = int(rows), int(cols)
            src.seek(int(offset))
            if dtype == "f32le":
                yield name, (rows,), src.read(int(size))
            else:
                codes = np.fromfile(src, dtype=np.int8, count=rows * cols).reshape(rows, cols)
                src.seek(int(scale_offset))
                scales = np.fromfile(src, dtype="<f4", count=rows)
                yield name, (rows, cols), (codes * scales[:, None]).astype("<f4", copy=False)


def verify(executable, weights, reference):
    cases = json.loads((ROOT / "tests/reference/smollm2.json").read_text())["cases"]
    cases["boundary"] = dict(input_ids=[0, 49151, 49151])
    for name, case in cases.items():
        small = name == "boundary"
        request = dict(input_ids=case["input_ids"], max_new_tokens=3 if small else 8, cache="kv")
        expected, baseline = trace([executable, reference], request)
        check(expected["precision"] == "fp32", "expected expanded weights")
        threads = min(4, expected["max_threads"])
        modes = [("kv", threads)]
        if small:
            modes.extend([("off", 1), ("kv", 1)])
        for cache, count in modes:
            actual, data = trace([executable, weights], dict(request, cache=cache, threads=count))
            check(actual["precision"] == "int8", "expected compressed weights")
            check(actual["weight_bytes"] == (weights / "weights.bin").stat().st_size, "payload")
            for key in ("generated_ids", "stop_reason"):
                check(actual[key] == expected[key], f"{name}: {key}")
            if cache == "kv" and count == threads:
                check_simd([executable, weights], request, actual, data)
            check(data == baseline, f"{name}: states or logits differ from expanded model")
        print(f"{name}: identical to reconstructed FP32", flush=True)


if __name__ == "__main__":
    exe, source = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "expanded"
        write_weights(target, expanded(source))
        verify(exe.resolve(), source, target)
