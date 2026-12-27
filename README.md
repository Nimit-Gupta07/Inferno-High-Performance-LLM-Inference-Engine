# Inferno

A CPU inference engine for running SmolLM2-135M-Instruct locally. The goal is to generate text with a C++ transformer implementation, then measure how much work can be saved when different requests start with the same tokens.

**The experiment.** Imagine ten questions about the same document. A regular KV cache avoids recomputing earlier tokens while answering one question. Can a fixed memory budget keep enough of the document's attention keys and values between requests to reduce time to first token? Which prefixes should we evict when the cache fills up?

## Start here

| If you want to… | Read |
| --- | --- |
| Pick up work or hand it off | [Agent workflow](AGENTS.md) and [current progress](docs/PROGRESS.md) |
| Understand the design, milestones and tests | [Engineering plan](docs/PLAN.md) |
| Understand why the design changed or propose a change | [Decision log](docs/DECISIONS.md) |

Check the latest `main` and open pull requests before starting. Progress entries distinguish work on a branch from integrated results. A feature listed in the plan is a target until there is evidence in the repository.

## Intended demo

1. Load locally converted weights and generate a deterministic response. Compare token IDs and logits against a Python reference.
2. Repeat a prompt with a different question. Show how many tokens the engine reused, how many it processed, and how long the first token took.
3. Shrink the cache budget to force evictions. Replay the same requests under different policies, check the outputs and compare latency, memory and hit rates.

The C++ runtime loads FP32 weights, looks up token embeddings and runs the first SmolLM2 decoder block. The [block comparison](#compare-the-first-c-decoder-block) checks its output against the Python reference. Full C++ text generation is pending.

## Export the real model

The exporter requires NumPy. Install it with `python -m pip install numpy`. To use the inspector in the second command, [build it first](#run-the-first-systems-checks).

```sh
python tools/export_model.py artifacts/smollm2-fp32
./build/inferno_inspect artifacts/smollm2-fp32
```

The first command downloads the configuration and Safetensors checkpoint from the revision pinned in `tools/weights.py`. It converts the checkpoint to the Inferno FP32 format. The output directory must be new. The download is temporary and the export is about 538 MB. For an offline export, pass `--checkpoint PATH` pointing to a directory with the pinned `config.json` and `model.safetensors`. Verify the source of local files before using them. The exporter validates their structure but cannot establish their revision from their contents.

The inspector should report `smollm2-135m-instruct tensors=272 bytes=538060032`. This confirms the weight layout can be loaded.

## Generate the Python reference

Use a separate Python environment for the reference dependencies. From the repository root with that environment activated, run

```sh
python -m pip install -r tools/requirements-reference.txt
python tools/reference.py
```

The script loads the original pinned checkpoint and tokenizer through Hugging Face Transformers. It runs two public prompts on the CPU and saves a compact `artifacts/reference/summary.json` plus full arrays in `plain.npz` and `chat.npz` in the same directory. The first run downloads the checkpoint into `artifacts/hf-cache/`. Use `python tools/reference.py --offline` to reuse it. The Inferno weight export is independent of this step.

Compare the summary with the [committed examples](tests/reference/smollm2.json). See the [fixture format](docs/CONTRACT.md#python-reference-fixtures) for the array layout and tolerances.

## Compare the first C++ decoder block

After [building the project](#run-the-first-systems-checks), [exporting the weights](#export-the-real-model) and [generating the reference](#generate-the-python-reference), run the following from the repository root. On Windows, use `build/inferno_block.exe`.

```sh
python tools/compare_block.py build/inferno_block
```

The comparison sends the exact prompt IDs from each local NumPy archive to C++. It checks all 576 outputs at every position against `block_0`, reports the maximum absolute error per prompt and exits with a nonzero status on a mismatch. The first mismatch includes its token position and column. The routine uses the [committed tolerances](tests/reference/smollm2.json).

To see the raw output for `The capital of France is`, run `echo 504 3575 282 4649 314 | ./build/inferno_block artifacts/smollm2-fp32`. Each of the five rows is the vector for one token after the first block.

## Run the first systems checks

Use CMake 3.20+, Ninja, a C++20 compiler and Python 3.9+. The tests use only the Python standard library. Run from the repository root.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
python tools/weights.py artifacts/tiny
./build/inferno_inspect artifacts/tiny
```

Use `python3` if needed. The writer requires a fresh output directory. Reuse an existing fixture by skipping the writer command. The inspector should print `fixture tensors=2 bytes=36`. The interchange test also verifies the matrix-vector result `[1.5, -0.5]` and checks corrupt exports. No download is needed.
