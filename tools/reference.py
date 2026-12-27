"""Generate CPU reference data for Inferno's plain and chat prompts."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from export_model import validate_config
from weights import MODEL_ID, REVISION


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "reference"
MAX_NEW_TOKENS = 8


def load_reference(offline):
    source = {
        "revision": REVISION,
        "cache_dir": str(ROOT / "artifacts" / "hf-cache"),
        "local_files_only": offline,
    }
    config = hf_hub_download(MODEL_ID, "config.json", **source)
    validate_config(json.loads(Path(config).read_text(encoding="utf-8")))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **source)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, **source, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager",
    ).cpu().eval()
    return tokenizer, model


def prompts(tokenizer):
    plain = "The capital of France is"
    yield "plain", plain, tokenizer.encode(plain, add_special_tokens=False)

    question = "What is the capital of France?"
    messages = [{"role": "user", "content": question}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    yield "chat", question, ids


def sample_states(states):
    length = len(states["block_0"])
    positions = sorted({0, length // 2, length - 1})
    columns = [0, 1, 2, 127, 287, 575]
    return {
        "positions": positions,
        "columns": columns,
        "values": {
            name: array[np.ix_(positions, columns)].tolist()
            for name, array in states.items()
        },
    }


@torch.inference_mode()
def run_prompt(tokenizer, model, name, prompt, ids, all_layers=False):
    generated = []
    logits = []
    states = {}
    # Recompute each prefix so the reference is independent of KV caching.
    for step in range(MAX_NEW_TOKENS):
        inputs = torch.tensor([ids + generated], dtype=torch.long)
        # Transformers replaces the last hidden state with the normalized
        # output. Capture the raw last block before final RMSNorm as well.
        last_block = []
        hook = None
        if step == 0 and all_layers:
            hook = model.model.norm.register_forward_pre_hook(
                lambda module, args: last_block.append(args[0][0].clone())
            )
        try:
            result = model(inputs, use_cache=False, logits_to_keep=1,
                           output_hidden_states=(step == 0))
        finally:
            if hook is not None:
                hook.remove()
        if step == 0:
            # Hidden state 0 is the embedding. The final state includes RMSNorm.
            hidden = result.hidden_states
            states = {
                "block_0": hidden[1][0].numpy(),
                "block_14": hidden[15][0].numpy(),
                "final_norm": hidden[-1][0].numpy(),
            }
            if all_layers:
                blocks = [h[0] for h in hidden[1:-1]] + last_block
                if len(blocks) != model.config.num_hidden_layers:
                    raise ValueError("Incomplete decoder trace")
                np.save(ARTIFACTS / f"{name}_blocks.npy", torch.stack(blocks).numpy())
        scores = result.logits[0, -1]
        logits.append(scores.numpy())
        next_id = scores.argmax().item()
        generated.append(next_id)
        if next_id == tokenizer.eos_token_id:
            break

    logits = np.stack(logits)
    if not all(np.isfinite(a).all() for a in [*states.values(), logits]):
        raise ValueError(f"Non-finite reference output for {name}")
    np.savez(ARTIFACTS / f"{name}.npz", input_ids=ids, generated_ids=generated,
             logits=logits, **states)
    top = np.argsort(-logits[0], kind="stable")[:5]
    return {
        "prompt": prompt,
        "template": "user + generation prompt" if name == "chat" else "none",
        "input_ids": ids,
        "position_ids": list(range(len(ids))),
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
        "stop_reason": "eos" if generated[-1] == tokenizer.eos_token_id else "limit",
        "first_token_top5": [{"id": int(i), "logit": float(logits[0, i])} for i in top],
        "greedy_logits": logits[np.arange(len(generated)), generated].tolist(),
        "hidden_samples": sample_states(states),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the cached checkpoint only")
    parser.add_argument("--all-layers", action="store_true",
                        help="Also save prompt outputs of every block for compare_decoder.py")
    parser.add_argument("--summary", type=Path, default=ARTIFACTS / "summary.json",
                        help="Destination for the compact JSON fixture")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tokenizer, model = load_reference(args.offline)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    packages = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface-hub")
    summary = {
        "model": MODEL_ID,
        "revision": REVISION,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in packages},
        "settings": {
            "device": "cpu", "dtype": "float32", "attention": "eager",
            "threads": torch.get_num_threads(), "use_cache": False, "sampling": "greedy",
            "max_new_tokens": MAX_NEW_TOKENS, "eos_id": tokenizer.eos_token_id,
        },
        "tolerances": {"atol": 1e-4, "rtol": 1e-4},
        "cases": {},
    }
    for name, prompt, ids in prompts(tokenizer):
        case = run_prompt(tokenizer, model, name, prompt, ids, args.all_layers)
        summary["cases"][name] = case
        print(name, case["generated_ids"], repr(case["generated_text"]))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
