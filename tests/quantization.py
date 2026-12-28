"""Exercise Python conversion and C++ mixed-weight loading together."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quantize import convert
from weights import write_weights


class Quantization(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "fp32"
        self.dst = Path(tmp.name) / "int8"
        tensors = [
            ("matrix", (2, 3), struct.pack("<6f", -254, 127, 254, 0, 0, 0)),
            ("input", (3,), struct.pack("<3f", 2, -1, 0.5)),
        ]
        write_weights(self.src, tensors, profile="fixture", revision="v1")

    def test_round_trip(self):
        stats = convert(self.src, self.dst)
        self.assertEqual(stats["scale_bytes"], 8)
        self.assertEqual(stats["max_abs_error"], 1)
        self.assertAlmostEqual(stats["mean_abs_error"], 1 / 6)
        self.assertAlmostEqual(stats["rmse"], (1 / 6)**0.5)
        subprocess.run([runtime, self.dst], check=True)
        with self.assertRaises(FileExistsError):
            convert(self.src, self.dst)

    def test_corruption(self):
        convert(self.src, self.dst)
        payload = self.dst / "weights.bin"
        manifest = self.dst / "manifest.tsv"
        raw = payload.read_bytes()
        text = manifest.read_text()

        def reject(data, lines, message):
            payload.write_bytes(data)
            manifest.write_text(lines)
            result = subprocess.run([inspect, self.dst], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(message, result.stderr)

        reject(raw[:-1], text, "payload size")
        reject(b"\x80" + raw[1:], text, "INT8 code")
        for scale in [0, -1, float("nan"), float("inf")]:
            reject(raw[:6] + struct.pack("<f", scale) + raw[10:], text, "row scale")
        reject(raw, text.replace("i8\t6\t8", "i8\t4\t8"), "scale range")
        reject(raw, text.replace("i8\t6\t8", "i8\t6\t4"), "scale range")
        reject(raw, text.replace("i8\t6\t8", "f32le\t6\t8"), "tensor type")

    def test_bad_source(self):
        payload = self.src / "weights.bin"
        raw = payload.read_bytes()
        for data in [raw[:-1], raw + b"x", struct.pack("<f", float("nan")) + raw[4:]]:
            payload.write_bytes(data)
            with self.assertRaises(ValueError):
                convert(self.src, self.dst)
            self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    runtime, inspect = sys.argv[1:]
    unittest.main(argv=sys.argv[:1])
