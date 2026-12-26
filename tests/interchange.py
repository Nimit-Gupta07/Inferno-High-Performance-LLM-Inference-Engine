from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import weights


def verify(root, test, inspect):
    target = root / "tiny model"
    weights.fixture(target)
    subprocess.run([test, target], check=True)
    result = subprocess.check_output([inspect, target], text=True)
    if result.strip() != "fixture tensors=2 bytes=36":
        raise RuntimeError(result)
    manifest = target / "manifest.tsv"
    payload = target / "weights.bin"
    header, matrix, vector = manifest.read_text().splitlines()
    original = payload.read_bytes()

    def reject(lines, raw, message):
        manifest.write_text("\n".join(lines) + "\n")
        payload.write_bytes(raw)
        run = subprocess.run([inspect, target], text=True, capture_output=True)
        if run.returncode != 1 or message not in run.stderr:
            raise RuntimeError(f"expected {message}, got {run}")

    valid = [header, matrix, vector]
    for broken in [original[:-1], original + b"x"]:
        reject(valid, broken, "payload size")
    reject(valid[:2], original, "incomplete")
    reject(valid + [matrix], original, "duplicate")
    reject([header.replace("f32le", "f16le"), matrix, vector], original, "format")
    reject([header.replace("v1", "v2"), matrix, vector], original, "revision")
    reject([header, matrix + "\textra", vector], original, "malformed")
    reject([header, matrix.replace("2\t3", "3\t2"), vector], original, "shape")
    for offset in [0, 20, 28]:
        bad = vector.replace("\t24\t", f"\t{offset}\t")
        reject([header, matrix, bad], original, "byte range")
    reject([header, matrix, vector[:-2] + "16"], original, "byte range")

    model = [f"INFERNO1\t{weights.PROFILE}\t{weights.REVISION}\tf32le"]
    total = 0
    for name, shape in weights.model_shapes().items():
        rows, cols = shape if len(shape) == 2 else (shape[0], 1)
        length = rows * cols * 4
        model.append(f"{name}\t{rows}\t{cols}\t{total}\t{length}")
        total += length
    if len(model) != 273 or total != 134_515_008 * 4:
        raise RuntimeError(f"unexpected schema: {len(model)-1} tensors, {total} bytes")
    reject(model, b"", "payload size")

    for bad in [[], [("matrix", (2, 3), b"")], [("matrix", (3, 2), original[:24])]]:
        try:
            weights.write_weights(root / "bad", bad, profile="fixture", revision="v1")
        except ValueError:
            if (root / "bad").exists():
                raise RuntimeError("partial output left behind")
        else:
            raise RuntimeError("writer accepted invalid input")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp), *sys.argv[1:])
