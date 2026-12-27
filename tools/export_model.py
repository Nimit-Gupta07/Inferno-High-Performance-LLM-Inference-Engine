"""Export the pinned SmolLM2 Safetensors checkpoint to Inferno FP32 weights."""

import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from urllib.request import urlopen

import numpy as np

from weights import MODEL_ID, REVISION, model_shapes, write_weights


def validate_config(config):
    expected = {
        "model_type": "llama", "hidden_size": 576, "intermediate_size": 1536,
        "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
        "vocab_size": 49152, "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-5, "rope_theta": 100000, "hidden_act": "silu",
        "tie_word_embeddings": True, "attention_bias": False, "mlp_bias": False,
        "rope_scaling": None, "rope_interleaved": False,
    }
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f"unsupported config {key}: {config.get(key)!r}; expected {value!r}")
    for key, value in {"head_dim": 64, "pretraining_tp": 1, "partial_rotary_factor": 1.0}.items():
        if config.get(key, value) != value:
            raise ValueError(f"unsupported config {key}: {config[key]!r}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def checkpoint_tensors(path):
    """Read the supported Safetensors dtypes one tensor at a time."""
    shapes = model_shapes()
    sizes = {"BF16": 2, "F16": 2, "F32": 4}
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated Safetensors header length")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 0 < header_size <= 16 * 1024 * 1024:
            raise ValueError("invalid Safetensors header size")
        header_bytes = source.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError("truncated Safetensors header")
        header = json.loads(header_bytes, object_pairs_hook=unique_object)
        header.pop("__metadata__", None)
        if set(header) != set(shapes):
            missing = sorted(set(shapes) - set(header))
            extra = sorted(set(header) - set(shapes))
            raise ValueError(f"checkpoint tensor names differ: missing={missing[:3]}, extra={extra[:3]}")
        ranges = []
        for name, shape in shapes.items():
            item = header[name]
            dtype = item["dtype"]
            if tuple(item["shape"]) != shape or dtype not in sizes:
                raise ValueError(f"unsupported shape or dtype: {name}")
            start, end = item["data_offsets"]
            count = int(np.prod(shape))
            if type(start) is not int or type(end) is not int or start < 0 or end - start != count * sizes[dtype]:
                raise ValueError(f"invalid tensor range: {name}")
            ranges.append((start, end))
        cursor = 0
        for start, end in sorted(ranges):
            if start != cursor:
                raise ValueError("overlapping or noncontiguous Safetensors data")
            cursor = end
        if path.stat().st_size != 8 + header_size + cursor:
            raise ValueError("Safetensors payload size mismatch")

        for name, shape in shapes.items():
            item = header[name]
            start, end = item["data_offsets"]
            source.seek(8 + header_size + start)
            raw = source.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"truncated tensor: {name}")
            if item["dtype"] == "BF16":
                bits = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
                values = bits.view("<f4")
            else:
                dtype = "<f2" if item["dtype"] == "F16" else "<f4"
                values = np.frombuffer(raw, dtype=dtype).astype("<f4", copy=False)
            yield name, shape, values


def download_checkpoint(directory):
    base = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
    for filename in ("config.json", "model.safetensors"):
        with urlopen(f"{base}/{filename}", timeout=120) as response:
            with (directory / filename).open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)


def export_checkpoint(checkpoint, output):
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    validate_config(config)
    write_weights(output, checkpoint_tensors(checkpoint / "model.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new Inferno export directory")
    parser.add_argument("--checkpoint", type=Path, help="local directory containing the pinned config and model.safetensors")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    if args.checkpoint:
        export_checkpoint(args.checkpoint, args.output)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            download_checkpoint(directory)
            export_checkpoint(directory, args.output)
    print(f"Exported {MODEL_ID} at {REVISION} to {args.output}")


if __name__ == "__main__":
    main()
