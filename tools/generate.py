"""Tokenize a prompt, run the Inferno C++ decoder and print the continuation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from transformers import AutoTokenizer

from weights import MODEL_ID, REVISION


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="Path to inferno_generate")
    parser.add_argument("prompt")
    parser.add_argument("--plain", action="store_true", help="Complete text without chat formatting")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--cache", choices=("off", "kv"), default="kv")
    parser.add_argument("--simd", action="store_true", help="Use AVX2 when available")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stats", action="store_true", help="Print runtime statistics on stderr")
    parser.add_argument("--offline", action="store_true", help="Use the cached tokenizer")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "smollm2-fp32")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=str(ROOT / "artifacts" / "hf-cache"),
        local_files_only=args.offline,
    )
    if args.plain:
        ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    else:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True
        )
    request = {"input_ids": ids, "max_new_tokens": args.max_new_tokens,
               "cache": args.cache, "threads": args.threads, "simd": args.simd}
    output = subprocess.check_output(
        [args.executable.resolve(), args.weights], text=True, input=json.dumps(request) + "\n"
    )
    response = json.loads(output)
    if "error" in response:
        parser.error(response["error"])
    print(tokenizer.decode(response["generated_ids"], skip_special_tokens=True))
    if args.stats:
        print(json.dumps(response), file=sys.stderr)


if __name__ == "__main__":
    main()
