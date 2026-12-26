"""Write Inferno v1 tensors from an iterable of (name, shape, FP32 bytes)."""

import argparse
from pathlib import Path
import struct
import tempfile

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROFILE = "smollm2-135m-instruct"


def model_shapes():
    shapes = {"model.embed_tokens.weight": (49152, 576), "model.norm.weight": (576,)}
    block = {
        "input_layernorm": (576,),
        "post_attention_layernorm": (576,),
        "self_attn.q_proj": (576, 576),
        "self_attn.k_proj": (192, 576),
        "self_attn.v_proj": (192, 576),
        "self_attn.o_proj": (576, 576),
        "mlp.gate_proj": (1536, 576),
        "mlp.up_proj": (1536, 576),
        "mlp.down_proj": (576, 1536),
    }
    for i in range(30):
        for suffix, shape in block.items():
            shapes[f"model.layers.{i}.{suffix}.weight"] = shape
    return shapes


def write_weights(directory, tensors, *, profile=PROFILE, revision=REVISION):
    if (profile, revision) == (PROFILE, REVISION):
        pending = model_shapes()
    elif (profile, revision) == ("fixture", "v1"):
        pending = {"matrix": (2, 3), "input": (3,)}
    else:
        raise ValueError("unsupported profile or revision")
    target = Path(directory)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"INFERNO1\t{profile}\t{revision}\tf32le"]
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        with (stage / "weights.bin").open("wb") as out:
            for name, shape, raw in tensors:
                if name not in pending or tuple(shape) != pending[name]:
                    raise ValueError(f"unexpected tensor or shape: {name}")
                shape = pending.pop(name)
                rows, cols = shape if len(shape) == 2 else (shape[0], 1)
                data = memoryview(raw).cast("B")
                if len(data) != rows * cols * 4:
                    raise ValueError(f"bad byte length: {name}")
                lines.append(f"{name}\t{rows}\t{cols}\t{out.tell()}\t{len(data)}")
                out.write(data)
        if pending:
            raise ValueError(f"missing tensor: {next(iter(pending))}")
        (stage / "manifest.tsv").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        stage.rename(target)


def fixture(directory):
    tensors = [
        ("matrix", (2, 3), struct.pack("<6f", 1, 2, 3, -1, 0.5, 4)),
        ("input", (3,), struct.pack("<3f", 2, -1, 0.5)),
    ]
    write_weights(directory, tensors, profile="fixture", revision="v1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a tiny synthetic Inferno fixture")
    parser.add_argument("output", type=Path)
    fixture(parser.parse_args().output)
