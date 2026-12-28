"""Convert a validated Inferno v1 FP32 export to row-scaled INT8."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from weights import PROFILE, REVISION, model_shapes


def quantize_rows(x):
    peak = np.max(np.abs(x), axis=1)
    scales = (peak / 127).astype("<f4")
    scales[peak == 0] = 1
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("row scale outside valid FP32 range")
    codes = np.rint(x / scales[:, None]).clip(-127, 127).astype(np.int8)
    return codes, scales


def convert(source, target):
    if target.exists():
        raise FileExistsError(target)
    manifest = source / "manifest.tsv"
    if manifest.stat().st_size > 65536:
        raise ValueError("manifest too large")
    header, *lines = manifest.read_text(encoding="ascii").splitlines()
    magic, profile, revision, dtype = header.split()
    if (magic, dtype) != ("INFERNO1", "f32le"):
        raise ValueError("expected Inferno v1 FP32")
    if (profile, revision) == (PROFILE, REVISION):
        pending = model_shapes()
    elif (profile, revision) == ("fixture", "v1"):
        pending = {"matrix": (2, 3), "input": (3,)}
    else:
        raise ValueError("unsupported model or revision")

    output = [f"INFERNO2\t{profile}\t{revision}\ti8row-f32le"]
    count = scale_bytes = matrices = 0
    max_error = absolute = squared = 0.0
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        with (source / "weights.bin").open("rb") as src, (stage / "weights.bin").open("wb") as dst:
            for line in lines:
                name, r, c, start, length = line.split()
                shape = pending.pop(name, None)
                if not shape or (int(r), int(c)) != (shape[0], shape[-1] if len(shape) == 2 else 1):
                    raise ValueError(f"invalid name or shape: {name}")
                rows, cols = int(r), int(c)
                if int(start) != src.tell() or int(length) != rows * cols * 4:
                    raise ValueError(f"invalid byte range: {name}")
                offset = dst.tell()
                quant = cols > 1
                length = rows * cols * (1 if quant else 4)
                scales = np.empty(rows if quant else 0, dtype="<f4")
                # Bound scratch space even for the tied vocabulary matrix.
                for i in range(0, rows, 1024):
                    n = min(1024, rows - i)
                    raw = src.read(n * cols * 4)
                    if len(raw) != n * cols * 4:
                        raise ValueError(f"truncated tensor: {name}")
                    x = np.frombuffer(raw, dtype="<f4").reshape(n, cols)
                    if not np.isfinite(x).all():
                        raise ValueError(f"nonfinite tensor: {name}")
                    if not quant:
                        dst.write(raw)
                        continue
                    q, scale = quantize_rows(x)
                    dst.write(q)
                    scales[i:i+n] = scale
                    error = np.abs(q * scale[:, None] - x).astype(np.float64)
                    max_error = max(max_error, float(error.max()))
                    absolute += float(error.sum())
                    squared += float(np.square(error).sum())
                    count += x.size
                scale_offset = dst.tell() if quant else 0
                dst.write(scales)
                scale_bytes += scales.nbytes
                matrices += int(quant)
                kind = "i8" if quant else "f32le"
                output.append(f"{name}\t{rows}\t{cols}\t{offset}\t{length}\t{kind}\t{scale_offset}\t{scales.nbytes}")
            if pending or src.read(1):
                raise ValueError("missing tensors or trailing bytes")
            before, after = src.tell(), dst.tell()
        (stage / "manifest.tsv").write_text("\n".join(output) + "\n", encoding="ascii")
        stage.rename(target)
    return dict(matrices=matrices, codes=count, scale_bytes=scale_bytes,
                fp32_bytes=before, payload_bytes=after, reduction_percent=100 * (1 - after / before),
                max_abs_error=max_error, mean_abs_error=absolute / count, rmse=(squared / count)**0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.target), indent=2))
