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
    parser.add_argument("--next-prompt", action="append", default=[],
                        help="Additional independent prompt in the same engine process (repeatable)")
    parser.add_argument("--prefix-bytes", type=int, help="Retained snapshot budget for prefix mode")
    parser.add_argument("--prefix-policy", choices=("fifo", "lru", "lfu", "overlap"),
                        help="Prefix eviction policy (default: lru)")
    parser.add_argument("--plain", action="store_true", help="Complete text without chat formatting")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--cache", choices=("off", "kv", "prefix"), default="kv")
    parser.add_argument("--simd", action="store_true", help="Use AVX2 when available")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stats", action="store_true", help="Print runtime statistics on stderr")
    parser.add_argument("--offline", action="store_true", help="Use the cached tokenizer")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "smollm2-fp32")
    args = parser.parse_args()

    if args.cache != "prefix" and (args.prefix_bytes is not None or args.prefix_policy):
        parser.error("--prefix-bytes and --prefix-policy require --cache prefix")
    if args.prefix_bytes is not None and args.prefix_bytes < 0:
        parser.error("--prefix-bytes requires a nonnegative value")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=str(ROOT / "artifacts" / "hf-cache"),
        local_files_only=args.offline,
    )
    command = [args.executable.resolve(), args.weights]
    if args.prefix_bytes is not None:
        command.extend(["--prefix-bytes", str(args.prefix_bytes)])
    if args.prefix_policy:
        command.extend(["--prefix-policy", args.prefix_policy])
    requests = []
    for prompt in [args.prompt, *args.next_prompt]:
        if args.plain:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        else:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
            )
        requests.append(json.dumps(dict(input_ids=ids, max_new_tokens=args.max_new_tokens,
                                        cache=args.cache, threads=args.threads, simd=args.simd)))
    output = subprocess.check_output(command, text=True, input="\n".join(requests) + "\n")
    if len(output.splitlines()) != len(requests):
        raise RuntimeError("expected one reply per prompt")
    for line in output.splitlines():
        response = json.loads(line)
        if "error" in response:
            parser.error(response["error"])
        print(tokenizer.decode(response["generated_ids"], skip_special_tokens=True))
        if args.stats:
            print(json.dumps(response), file=sys.stderr)


if __name__ == "__main__":
    main()
