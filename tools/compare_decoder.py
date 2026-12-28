"""Compare Inferno generation with the pinned PyTorch fixtures."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from weights import MODEL_ID, REVISION


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts" / "reference"


def check(label, actual, expected, tolerances):
    if actual.shape != expected.shape:
        raise ValueError(f"{label}: got {actual.shape}, expected {expected.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{label}: non-finite values")
    error = np.abs(actual - expected)
    matches = np.isclose(actual, expected, **tolerances)
    print(f"  {label}: {matches.sum()}/{matches.size} within tolerance, "
          f"max absolute error {error.max():.9g}")
    for index in np.argwhere(~matches)[:3]:
        key = tuple(map(int, index))
        print(f"    {key}: C++ {actual[key]:.9g}, PyTorch {expected[key]:.9g}")
    return bool(matches.all())


def compare(args, name, reference):
    case = reference["cases"][name]
    tolerances = reference["tolerances"]
    ids = case["input_ids"]
    with np.load(REFERENCE / f"{name}.npz") as source:
        expected = dict(source)
    if (expected["input_ids"].tolist() != ids or
            expected["generated_ids"].tolist() != case["generated_ids"]):
        raise ValueError(f"{name} token IDs differ from the committed reference")
    request = {"input_ids": ids, "max_new_tokens": reference["settings"]["max_new_tokens"],
               "cache": args.cache, "threads": args.threads, "simd": args.simd}
    with TemporaryDirectory() as directory:
        trace = Path(directory) / "decoder.f32"
        output = subprocess.check_output(
            [args.executable.resolve(), args.weights, "--trace", trace],
            input=json.dumps(request) + "\n", text=True,
        )
        result = json.loads(output)
        if "error" in result:
            raise RuntimeError(result["error"])
        data = np.fromfile(trace, dtype="<f4")

    generated = result["generated_ids"]
    print(f"{name}: {generated}, stop={result['stop_reason']}")
    if result["prompt_tokens"] != len(ids) or result["reused_tokens"] != 0:
        raise ValueError("Unexpected prompt or cross-request reuse count")
    state_size = 31 * len(ids) * 576
    states = data[:state_size].reshape(31, len(ids), 576)
    logits = data[state_size:].reshape(len(generated), 49152)
    if logits.argmax(axis=1).tolist() != generated:
        raise ValueError("Generated IDs are inconsistent with greedy logits")
    if args.all_layers:
        blocks = np.load(REFERENCE / f"{name}_blocks.npy")
        passed = check("blocks [layer, position, column]", states[:30], blocks, tolerances)
    else:
        passed = check("block 0", states[0], expected["block_0"], tolerances)
        passed &= check("block 14", states[14], expected["block_14"], tolerances)
    passed &= check("final norm", states[30], expected["final_norm"], tolerances)

    # After the first different token, the two models are scoring different prompts.
    target = case["generated_ids"]
    common = 0
    for actual, wanted in zip(generated, target):
        common += 1
        if actual != wanted:
            break
    passed &= check("logits", logits[:common], expected["logits"][:common], tolerances)
    if generated != target or result["stop_reason"] != case["stop_reason"]:
        print(f"  Expected {target}, stop={case['stop_reason']}")
        return False
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--cache", choices=("off", "kv"), default="off")
    parser.add_argument("--simd", action="store_true", help="Use AVX2 when available")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "smollm2-fp32")
    parser.add_argument("--all-layers", action="store_true",
                        help="Compare every prompt block from reference.py --all-layers")
    args = parser.parse_args()
    path = ROOT / "tests" / "reference" / "smollm2.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference["model"] != MODEL_ID or reference["revision"] != REVISION:
        raise ValueError("Unexpected model revision")
    results = [compare(args, name, reference) for name in ("plain", "chat")]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
