# CPU decoding on two SmolLM2 prompts

See the [M4 comparison](M4.md) for the full precision, SIMD and thread sweep with raw data. Earlier measurements below use separate runs and hardware.

On the 37-token chat prompt, median model time for eight generated IDs fell from **19.70 s to 2.79 s** with request-local KV caching at one thread. With KV enabled, increasing the requested thread count from one to eight reduced the median from **2.79 s to 0.94 s** in a separate sweep. These are short local CPU tests with a warm model. They do not measure Python startup, tokenization, loading weights, JSON handling or terminal output.

## Reproduce

Use the commit containing [cpu-samples.csv](cpu-samples.csv) with the [FP32 export](../README.md#export-the-real-model). Tested on Windows x64, AMD Ryzen AI 7 350 (16 logical CPUs), GCC 15.2, CMake 4.2, Ninja, C++20, Release `-O3 -DNDEBUG`, OpenMP enabled. Model and tokenizer: SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

```sh
cmake -S . -B build-m4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DINFERNO_OPENMP=ON -DINFERNO_TEST_WEIGHTS=artifacts/smollm2-fp32
cmake --build build-m4
ctest --test-dir build-m4 --output-on-failure
python bench/decode.py build-m4/inferno_generate.exe --cache kv --threads 1 2 4 8 --runs 4
python bench/decode.py build-m4/inferno_generate.exe --cache off kv --threads 1 --runs 3
```

Omit the executable suffix on Linux. The first experiment needs eight available logical CPUs. Each command loads the model once and warms up each setting with a one-token prompt and two output tokens. Trial order rotates across settings. Both [public fixtures](../tests/reference/smollm2.json) generated eight IDs including EOS when selected. Every run checked exact IDs and stop reasons. The CSV retains timing and counter fields from stdout, tagged by experiment.

## Single-thread cache comparison

| Prompt | Cache | Evaluated positions | Time to first token (ms) | Decode (ms) | Total (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain, 5 tokens | Off | 68 | 320.10 | 3912.61 | 4232.72 |
| Plain, 5 tokens | KV | 12 | 318.16 | 535.75 | 856.78 |
| Chat, 37 tokens | Off | 324 | 2251.60 | 17446.12 | 19701.77 |
| Chat, 37 tokens | KV | 44 | 2254.51 | 536.96 | 2791.46 |

Both modes still process the entire prompt once. After the first selection, only seven additional positions are evaluated in KV mode. The final selected ID is never fed back. Cache allocation for the chat case was 44 × 46,080 = 2,027,520 bytes. There is no reuse between requests.

## Thread sweep with KV enabled

| Threads | Plain total (ms) | Chat total (ms) | Chat time to first token (ms) | Chat decode (ms) | Chat decode tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 854.10 | 2788.19 | 2251.83 | 536.36 | 13.05 |
| 2 | 526.95 | 1726.44 | 1399.50 | 326.94 | 21.41 |
| 4 | 361.30 | 1160.50 | 949.02 | 215.32 | 32.51 |
| 8 | 275.32 | 939.61 | 769.12 | 170.74 | 41.00 |

Each time column is a separate median. Total is the median of each trial's first-token time plus decode time. Rate is seven divided by median decode seconds. The CLI emits the whole response together, so first-token time means selection inside C++. These small samples do not establish tail latency or an optimal thread count for other machines.

A separate one-request check of Windows peak working set on the chat case measured 518.54 MiB uncached at one thread and 520.39, 520.75, 520.79 and 520.88 MiB with KV at 1, 2, 4 and 8 threads. These process measurements include the model and runtime. Use `kv_bytes` and `kv_capacity_bytes` for the exact cache payload.

## Correctness limits

The cached one-, four- and eight-thread C++ traces matched the original uncached M2 execution byte for byte on both prompts. The standard PyTorch comparison passed. The separate all-layer comparison found two intermediate values outside tolerance, also present before this optimization. See the [progress log](../docs/PROGRESS.md) for coordinates and environment details. No tolerance was relaxed.

## Weight precision

M4.2 uses the pinned SmolLM2 exports on Windows x64, Intel Core i7-8650U, Clang 23.1.8, Release `-O3 -DNDEBUG`, OpenMP, four threads, request-local KV and eight generated IDs. These measurements use a different machine from the earlier CPU sweeps. Install NumPy and psutil for this script (tested with 2.4.3 and 7.2.2).

```sh
python bench/precision.py build-m4/inferno_generate.exe --threads 4 --runs 3
```

The [raw samples](precision-samples.jsonl) include greedy outputs. For each prompt, two loaded processes each warm up on one token with two generated IDs. Timed requests alternate which precision runs first. Total time is the median of three sums of first-token and decode time. Windows peak working set is the largest process high-water mark reported after a request. These measurements exclude tokenizer and load time from latency.

| Prompt | FP32 ms | INT8 ms | FP32 peak MiB | INT8 peak MiB | Fixed-history top-1 matches | Logit MAE | Logit max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 847.97 | 1070.78 | 518.98 | 135.02 | 7/8 | 0.17065 | 1.03114 |
| Chat | 2694.17 | 3337.95 | 520.40 | 136.50 | 7/8 | 0.25550 | 1.17735 |

Logit comparisons use separate untimed traces of 49,152 logits per step. After the first disagreement the script replays FP32 tokens so both models score identical histories. During free generation the plain continuations diverged at token five. On chat, FP32 chose EOS at token eight and INT8 continued with token 657 until the limit. These two short cases show lower memory and higher latency for the current INT8 kernel. They do not establish general model quality.
