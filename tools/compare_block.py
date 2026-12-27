"""Compare every output of Inferno's first decoder block with the Python fixtures."""

import argparse
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np

from weights import MODEL_ID, REVISION


ROOT = Path(__file__).resolve().parents[1]


def compare(executable, weights, name, case, tolerances):
    path = ROOT / "artifacts" / "reference" / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Run python tools/reference.py first.")
    with np.load(path) as archive:
        ids = archive["input_ids"]
        expected = archive["block_0"]
    if ids.tolist() != case["input_ids"] or expected.shape != (len(ids), 576):
        raise ValueError(f"{name} reference has incompatible IDs or dimensions")
    samples = case["hidden_samples"]
    selected = expected[np.ix_(samples["positions"], samples["columns"])]
    if not np.allclose(selected, samples["values"]["block_0"], **tolerances):
        raise ValueError(f"{name} reference differs from the committed samples")

    result = subprocess.run(
        [executable, weights], input=" ".join(map(str, ids)), text=True,
        stdout=subprocess.PIPE, check=True,
    )
    actual = np.loadtxt(StringIO(result.stdout), dtype=np.float32, ndmin=2)
    if actual.shape != expected.shape:
        raise ValueError(f"{name} expected {expected.shape}, got {actual.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name} contains non-finite values")

    error = np.abs(actual - expected)
    matches = np.isclose(actual, expected, **tolerances)
    print(f"{name}: {len(ids)} tokens, {matches.sum()}/{matches.size} values within "
          f"tolerance, max absolute error {error.max():.9g}")
    if not matches.all():
        pos, col = np.argwhere(~matches)[0]
        print(f"First mismatch at position {pos}, column {col}: "
              f"C++ {actual[pos, col]}, Python {expected[pos, col]}")
    return matches.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="Path to inferno_block")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "smollm2-fp32")
    args = parser.parse_args()
    summary = ROOT / "tests" / "reference" / "smollm2.json"
    reference = json.loads(summary.read_text(encoding="utf-8"))
    if reference["model"] != MODEL_ID or reference["revision"] != REVISION:
        raise ValueError("Reference and weight revisions differ")
    results = [
        compare(args.executable.resolve(), args.weights, name, reference["cases"][name],
                reference["tolerances"])
        for name in ("plain", "chat")
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
