# Inferno

> **Experimental branch - M5.4 overlap-aware prefix eviction**
> This experiment compares an opt-in eviction policy with FIFO, LRU and LFU. The [initial results](docs/PREFIX_SCORING.md#two-controlled-traces) show both a gain and a loss. LRU remains the default pending broader benchmarks.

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

The C++ runtime executes all 30 SmolLM2 blocks, applies final RMSNorm and uses the embedding matrix to score the next token. Greedy decoding can retain keys and values for the current request. The optional prefix cache reuses matching token histories across independent requests in one process. Python handles tokenization and text display.

## Generate text with Inferno

Use a C++20 compiler, CMake 3.20+, Ninja and a Python environment with the [reference dependencies](#generate-the-python-reference). From the repository root, build the CLI and [export the weights](#export-the-real-model) once. Skip the export command if you already have the FP32 directory.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target inferno_generate
python tools/export_model.py artifacts/smollm2-fp32
python tools/generate.py build/inferno_generate "What is the capital of France?"
```

On Windows use `build/inferno_generate.exe`. The text command uses chat formatting and a limit of eight new tokens by default. Use `--plain` for text completion, `--max-new-tokens 16` for a longer reply or `--offline` if the tokenizer is cached. See the [JSON Lines interface](docs/CONTRACT.md#m2-request-interface) for direct token input.

The CLI uses nlohmann/json. CMake looks for an installed header, then downloads a SHA-256 pinned copy of v3.12.0 into the build directory if needed. For an offline build, point `-DINFERNO_JSON_INCLUDE_DIR=...` at the directory containing `nlohmann/json.hpp`. Use `-DINFERNO_BUILD_CLI=OFF` to build the library and diagnostics without JSON.

### Reuse prompt prefixes across requests

Keep one process open for multiple independent prompts from the same user. Pass additional prompts with `--next-prompt`. The wrapper still defaults to request-local KV caching.

```sh
python tools/generate.py build-m4/inferno_generate "The capital of France is" --next-prompt "The capital of Italy is" --next-prompt "The capital of France is" --cache prefix --plain --stats --max-new-tokens 2
```

With the pinned tokenizer each prompt has five tokens. The first request saves a snapshot. The second restores the three shared tokens and processes two new tokens. The third restores all five tokens from the first request. Look for `reused_tokens` of 0, 3 and 5. Generation still evaluates one feedback token per request for the second output ID.

The default snapshot budget is 128 MiB with LRU eviction. Select `--prefix-policy fifo`, `lru`, `lfu` or `overlap` and set the byte limit with `--prefix-bytes`. Zero disables retention. Oversized snapshots never displace existing entries. See the [session contract](docs/CONTRACT.md#m5-prefix-sessions) for JSON Lines requests, accounting and reset. Never share the same process across unrelated users.

### Force a prefix eviction

The following budget fits one five-token snapshot. The first two prompts share three tokens. Saving the second evicts the first, so the third request can reuse three tokens instead of five. Inspect `evictions` for this request and `prefix_stats` for the running totals.

```sh
python tools/generate.py build-m4/inferno_generate "The capital of France is" --next-prompt "The capital of Italy is" --next-prompt "The capital of France is" --plain --max-new-tokens 2 --cache prefix --prefix-bytes 500000 --prefix-policy lru --stats
```

See the [policy rules and example trace](docs/CONTRACT.md#m53-eviction-and-accounting) to compare all four policies with two slots.

### Experimental prefix scoring

Use `--cache prefix --prefix-policy overlap` to try [overlap-aware eviction](docs/PREFIX_SCORING.md). It estimates how much prefill work each snapshot uniquely saves per byte, weighted by recent demand. When two prompts share most of their tokens, the cache may drop one to keep a less recent but unique prompt. LRU remains the default.

Run `python bench/overlap.py build-m4/inferno_generate` with INT8 weights to compare two short request sequences against the other policies and check outputs against KV-only generation.

### Check the request-local KV cache

The text wrapper defaults to `--cache kv`. Add `--stats` to see timings and KV memory, or `--cache off` for full recomputation. Direct JSON requests default to off for compatibility. Each request starts empty.

```sh
python tests/cache.py build/inferno_generate artifacts/smollm2-fp32
python bench/decode.py build/inferno_generate --runs 3
```

The test compares complete FP32 traces, including every logit at each step, and checks isolation between requests. To include it in CTest, configure with `-DINFERNO_TEST_WEIGHTS=artifacts/smollm2-fp32`. The benchmark checks generated IDs and stop reasons, emits one JSON line per run and prints medians to stderr. Timing starts with token IDs already in memory. Decode throughput excludes the first token.

### Run CPU projections on multiple threads

With OpenMP available, choose the number of threads per request. The default is one. Try four threads on a machine with at least four logical CPUs.

```sh
python tools/generate.py build/inferno_generate "What is the capital of France?" --cache kv --threads 4 --stats
python bench/decode.py build/inferno_generate --cache kv --threads 1 2 4 --runs 3
```

The JSON reply reports the requested `threads` and supported `max_threads`. A build without OpenMP accepts one thread only. Use `-DINFERNO_OPENMP=OFF` for that build. To reproduce the local comparisons see the [CPU benchmark notes](bench/README.md).

### Compare CPU configurations

The [eight-way M4 benchmark](bench/M4.md) compares FP32 and INT8, scalar and AVX2, and one and four threads. The fastest tested configuration used four threads and AVX2 with INT8 weights. For exact reference token agreement on the two prompts, use FP32 with four threads and AVX2.

### Enable SIMD projections

Pass `--simd` to request AVX2 projections with either weight directory. The scalar path remains the default. Combine with `--threads` independently. Inspect `simd` in the stats to confirm that AVX2 ran. Unsupported builds and CPUs automatically use scalar projections.

```sh
python tools/generate.py build-m4/inferno_generate "What is the capital of France?" --weights artifacts/smollm2-int8 --simd --threads 4 --stats
python tools/compare_decoder.py build-m4/inferno_generate --cache kv --simd --threads 4
```

Configure with `-DINFERNO_AVX2=OFF` to exclude the specialized kernels. The PyTorch comparison above uses FP32. The optional real-model tests also compare SIMD to scalar results at the same precision.

### Compare generation with PyTorch

The commands below recreate both public prompt fixtures and compare all prompt positions after 30 blocks, final normalization, the 49,152 scores at each generation step, token IDs and stop reasons.

```sh
python tools/reference.py --all-layers
python tools/compare_decoder.py build/inferno_generate --all-layers
```

The comparison exits with a nonzero status if any checked value exceeds the [reference tolerances](docs/CONTRACT.md#python-reference-fixtures). See the [measured results and remaining differences](docs/PROGRESS.md). Without `--all-layers`, the original fixtures check blocks 0 and 14, final normalization and the same complete generation outputs.

## Export the real model

The exporter requires NumPy. Install it with `python -m pip install numpy`. To use the inspector in the second command, [build it first](#run-the-first-systems-checks).

```sh
python tools/export_model.py artifacts/smollm2-fp32
./build/inferno_inspect artifacts/smollm2-fp32
```

The first command downloads the configuration and Safetensors checkpoint from the revision pinned in `tools/weights.py`. It converts the checkpoint to the Inferno FP32 format. The output directory must be new. The download is temporary and the export is about 538 MB. For an offline export, pass `--checkpoint PATH` pointing to a directory with the pinned `config.json` and `model.safetensors`. Verify the source of local files before using them. The exporter validates their structure but cannot establish their revision from their contents.

The inspector should report `smollm2-135m-instruct tensors=272 bytes=538060032`. This confirms the weight layout can be loaded.

### Convert the FP32 export to INT8 (M4.1)

Use NumPy and a new destination directory. The converter runs offline and leaves the original export intact.

```sh
python tools/quantize.py artifacts/smollm2-fp32 artifacts/smollm2-int8
build-m4/inferno_inspect artifacts/smollm2-int8
```

The converter reports payload sizes and reconstruction error over matrix elements. The pinned export shrank from 538,060,032 to 135,439,104 bytes including row scales. The [v2 format](docs/CONTRACT.md#int8-storage-v2) supports loading, inspection and generation.

### Run weight-only INT8 inference (M4.2)

Use the same executable with either weight directory. The Python wrapper defaults to FP32. The engine reads the precision from the manifest. Add `--threads 4` for an OpenMP build with four available workers.

```sh
python tools/generate.py build-m4/inferno_generate "What is the capital of France?" --weights artifacts/smollm2-int8 --stats
```

INT8 can change the selected tokens and when generation stops. To test the implementation independently of this loss, enable the optional comparison with an explicitly reconstructed FP32 model. It requires NumPy and about 540 MB of temporary disk space.

```sh
cmake -S . -B build-m4 -DINFERNO_TEST_WEIGHTS=artifacts/smollm2-fp32 -DINFERNO_TEST_INT8_WEIGHTS=artifacts/smollm2-int8
cmake --build build-m4
ctest --test-dir build-m4 --output-on-failure
```

See the [precision comparison](bench/README.md#weight-precision) for fixed-history logit drift, free-running outputs, memory and latency.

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
