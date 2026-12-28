# Progress and handoffs

[Plan](PLAN.md) · [Decision log](DECISIONS.md) · [Workflow](../AGENTS.md)

Read the latest entries for each task and check open PRs and issues for work in flight. Append at the bottom. An entry supersedes earlier status only for the same task. Use UTC for new timestamps. Record both tracks separately to avoid overwriting a teammate's update.

## Starting queue

| Task | Track | Next deliverable | Depends on |
| --- | --- | --- | --- |
| M0-contract | Joint | Agree on manifest, request format, model revision and numerical tolerances | Review D-003 |
| M0-fixture | Model | Export a short public prompt, token IDs, reference logits and a small tensor example | M0-contract for final format |
| M0-loader | Systems | Create build target, loader, bounds checks and fixture test | M0-contract for final format |
| M1-block | Model | Match one decoder layer at more than one position | M0-fixture and M0-loader |
| M1-kernels | Systems | Test scalar kernels against known outputs | Synthetic examples can start immediately |

Queue entries are proposed tasks, not assignments. Record claims in a visible issue or draft PR. Add further task IDs under the [milestones](PLAN.md) as work proceeds.

## Entry format

```md
### YYYY-MM-DD HH:MM UTC | task ID | track | status
- Branch / PR / tested SHA:
- Changed files and behavior:
- Checks run and results:
- Decisions or blockers:
- Next action and dependency:
```

Use one of PLANNED, ACTIVE, BLOCKED, IN REVIEW, MERGED or VERIFIED. For VERIFIED include reproducible evidence. If a test was skipped, give the reason.

## History

### 2026-12-26 | SETUP | Joint | PLANNED
- Baseline: the repository was empty before the documentation bootstrap.
- Scope: engineering plan, handoff workflow and initial decision record. No runtime, model weights or benchmark results are included.
- Checks: documentation only. No executable tests exist at this baseline.
- Open decisions: D-003 and D-004.
- Next: resolve M0-contract together. The model track can inspect the checkpoint and the systems track can prepare a synthetic loader test in parallel.

### 2026-12-26 10:15 UTC | M0-contract / M0-loader / M1-kernels | Systems | VERIFIED

- Branch `systems/m0-loader`, base `b0d97ea`, issue #1. Verified locally on Windows with GCC 15.2, Ninja 1.13, CMake 4.2 and Python 3.13. See the issue for integration status.
- Implemented [v1](CONTRACT.md), CMake, Python writer, C++ loader and inspector, dot product, matvec, RMSNorm and stable softmax. No model forward pass yet.
- Ran `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON`, `cmake --build build`, `ctest --test-dir build --output-on-failure`. Both suites passed after correcting the expected parameter byte count. The tiny fixture produced [1.5, -0.5]. Invalid exports were rejected.
- Additional smoke check: generated zero-valued FP32 buffers for all shapes in `model_shapes()`, wrote a temporary export and ran `inferno_inspect`. It loaded 272 tensors totaling 538,060,032 bytes. These were synthetic values. No pretrained weights were available locally.
- Model track next: claim M0-fixture, implement the pinned exporter and reference comparisons using [the handoff](CONTRACT.md). Systems next: test kernel parity on model-sized inputs, then prepare per-layer KV storage and reset tests. Coordinate with M1-block before integrating.

### 2026-12-26 | M0-export | Model | ACTIVE

- Branch `model/m0-export`, base `fc8d653`. Pending integration into `main`.
- Added a NumPy exporter for the pinned Safetensors checkpoint, including architecture, tensor shape and payload checks. The exporter converts BF16 values to contiguous FP32 and uses the existing writer.
- Ran `python tools/export_model.py artifacts/smollm2-fp32` against the pinned Hugging Face revision. It produced 272 tensors and a 538,060,032-byte payload.
- C++ loading of the real export remains unconfirmed in this environment. CMake was unavailable and the installed MinGW compiler did not support C++20.
- Next: load the export with a C++20 build, then produce the Python reference fixture and compare logits during model implementation.

### 2026-12-27 12:04 UTC | M0-fixture | Model | VERIFIED

- Branch `model/m0-fixture` from `65dba3b` (merged exporter PR #2). Verification covers the Python reference only. Branch integration is pending.
- Added [reference.py](../tools/reference.py), [dependencies](../tools/requirements-reference.txt), [compact results](../tests/reference/smollm2.json) and regeneration instructions. See [the contract](CONTRACT.md#python-reference-fixtures) for the full local arrays.
- Ran `python tools/reference.py --summary tests/reference/smollm2.json` and `python tools/reference.py --offline` on CPU. The JSON and both NumPy archives had identical SHA-256 hashes across runs. Greedy IDs, scores and sampled hidden values matched the saved arrays in both cases.
- Plain text used 5 input tokens and predicted ID 7042 first. Chat used 37 input tokens and produced "The capital of France is Paris." followed by EOS. Both cases saved eight rows of 49,152 logits.
- Next for M1-block, compare the C++ first decoder block with `plain.npz` at positions 0, 2 and 4. C++ parity remains open.

### 2026-12-27 13:15 UTC | M1-block | Model | VERIFIED

- Branch `model/m1-block` from `ec9843a`. The exporter and Python fixtures are present on this base. The block is pending integration.
- Added [token embeddings and a decoder block](../src/model/block.cpp), the `inferno_block` CMake target and a [full comparison](../tools/compare_block.py) against both existing Python archives.
- Built on Windows with LLVM-MinGW Clang 23.1.8, CMake 4.5.2, Ninja and Release mode using static linking. Ran `cmake --build build-m1 --target inferno_block inferno_inspect --parallel 3`. Running `build-m1/inferno_inspect.exe artifacts/smollm2-fp32` loaded all 272 pretrained tensors (538,060,032 bytes).
- Ran `python tools/compare_block.py build-m1/inferno_block.exe` with the original absolute and relative tolerances of 1e-4. Plain passed 2,880/2,880 values (5 positions, max absolute error 2.67028809e-05). Chat passed 21,312/21,312 values (37 positions, max absolute error 5.91278076e-05).
- Only block 0 was compared. Next for M2, stack the layers, compare block 14 and final RMSNorm, then check the tied projection logits and greedy token IDs.

### 2026-12-27 16:14 UTC | M2-decoder | Model | ACTIVE

- Branch `model/m2-decoder` from `8cbbd1a`. Added the [30-layer decoder](../src/model/decoder.cpp), tied vocabulary projection, uncached greedy generation, JSON Lines CLI, [text wrapper](../tools/generate.py) and [comparison](../tools/compare_decoder.py). Pending integration.
- Windows, Clang 23.1.8, Release, Ninja, nlohmann/json 3.12.0. Ran `cmake --build build-m2 --target inferno_generate --parallel 3` and `python tools/reference.py --offline --all-layers`. The regenerated PyTorch summary matched the committed JSON byte for byte.
- `python tools/compare_decoder.py build-m2/inferno_generate.exe` passed the original checks on both prompts. All 16 greedy IDs and both stop reasons matched. All 24,192 final normalized values and 786,432 logits passed at atol = rtol = 1e-4. Maximum logit errors were 2.57492065e-05 (plain) and 3.05175781e-05 (chat).
- Adding `--all-layers` returned exit code 1. Plain passed 86,400/86,400 and chat passed 639,358/639,360 raw block values. Two chat values just before final normalization exceeded tolerance by about 0.000008 and 0.000005. Zero-based coordinates (block, position, column) were (29, 6, 19) and (29, 9, 378). Both absolute errors were 0.000109673.
- The initial FP32 accumulator had 414 block mismatches. Wider dot products reduced this to two. A diagnostic PyTorch double-precision run also differed from PyTorch FP32 at four chat coordinates. The C++ chat trace matched that double-precision trace within tolerance. Rounding is a likely contributor. Keep the FP32 reference and thresholds fixed.
- `python tools/generate.py build-m2/inferno_generate.exe "What is the capital of France?" --offline` returned "The capital of France is Paris." Next, check the two residual differences on another build before using this baseline for cache comparisons.

### 2026-12-27 23:00 UTC | M3-kv | Systems | VERIFIED

- Issue #6, `systems/m3-kv-cache` from merged M2 `010214c`. Added bounded per-layer FP32 K/V, incremental decode, memory counters, wrapper switches, parity checks and a benchmark. See D-M3-kv.
- Windows x64, GCC 15.2 Release. `ctest --test-dir build-m3 --output-on-failure` with real weights passed 3/3. Cached traces were byte-identical to both the off mode and the original M2 binary on plain and chat. The 37-token prompt with 8 generated IDs evaluated 44 positions instead of 324.
- Regenerated the offline FP32 reference using PyTorch 2.12.1 and Transformers 4.57.6. `python tools/compare_decoder.py build-m3/inferno_generate.exe --cache kv` passed both cases, all 16 IDs, 24,192 final values and 786,432 logits. With `--all-layers` two raw elements missed the original tolerances, plain (28,0,260) and chat (29,9,378). These coordinates differ in part from the prior environment. The unchanged M2 trace has exactly the same differences. No tolerance changes.
- `python bench/decode.py build-m3/inferno_generate.exe --runs 3` measured median chat decode of 17,623 ms off and 539 ms cached for the 7 tokens after first selection. Local smoke measurement only. Next compare independent CPU thread counts on the same binary and keep cache settings explicit.

### 2026-12-27 23:06 UTC | M4-threads | Systems | VERIFIED

- Issue #6, `systems/m4-threaded-matvec` from M3 `8a1f193`. Added optional OpenMP static row partitioning, explicit thread counts and a serial fallback. See D-M4-threads and the [benchmark notes and samples](../bench/README.md).
- Windows x64 GCC 15.2 Release. `ctest --test-dir build-m4 --output-on-failure` passed 3/3 with real weights. `python tools/compare_decoder.py build-m4/inferno_generate.exe --cache kv --threads 4` passed both cases. An additional eight-thread trace check matched the original M2 traces byte for byte. The M3 all-layer PyTorch caveat still applies.
- A separate `-DINFERNO_OPENMP=OFF` build passed 2/2 default tests. In the same CLI process a rejected two-thread request was followed by a successful single-thread generation. The text wrapper also ran offline with eight threads.
- Both sweeps passed exact greedy ID and stop checks for all 44 measured requests. Chat median model time was 19.70 s uncached, 2.79 s cached at one thread and 0.94 s cached at eight threads on this CPU. Results are specific to two short prompts.
- Remaining M4 work: evaluate SIMD and INT8 independently. Coordinate INT8 with the model track. M5 can build on request-local state, with separate accounting for any shared snapshots.

### 2026-12-28 | M4.1 | Model | VERIFIED LOCALLY

- Branch `model/m4-int8-storage` based on local snapshot f4bec70 of upstream e3c500f. Direct Git fetch failed, GitHub connector confirmed main. See D-M4.1.
- `python tools/quantize.py artifacts/smollm2-fp32 artifacts/smollm2-int8` converted 211 matrices. Payload fell from 538,060,032 to 135,439,104 bytes (74.83% smaller), including 818,688 scale bytes. Matrix MAE 0.00136091, RMSE 0.00164405, maximum absolute error 0.03637695. Independent readback found all errors within half a scale step plus rounding and 61 identical FP32 vectors.
- Windows Clang Release, `cmake --build build-m4 --parallel 3`, `build-m4/inferno_inspect.exe artifacts/smollm2-int8` loaded 272 tensors. `ctest --test-dir build-m4 --output-on-failure` passed 4/4 including quantization corruption cases and real FP32 cache parity.
- Local only. M4.2 must add INT8 inference and compare model outputs, runtime memory and timing. Storage measurements alone establish no throughput or quality claim.

### 2026-12-28 | M4.2 | Model | VERIFIED LOCALLY

- Branch `model/m4-int8-inference`, local base c21f0f1 matching merged main 31d3e24 via GitHub connector. Added mixed-precision projection dispatch, compressed token lookup and tied output, CLI precision and payload reporting. See D-M4.2.
- Windows Clang Release OpenMP. Configured both weight paths per README. `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 --output-on-failure` passed 5/5. INT8 matched the independently expanded checkpoint byte for byte on plain, chat and boundary traces. `python tools/compare_decoder.py build-m4/inferno_generate.exe --cache kv --threads 4` passed the standard FP32 PyTorch comparison. The prior all-layer caveat remains.
- `python bench/precision.py build-m4/inferno_generate.exe --threads 4 --runs 3` measured 14/16 top-1 agreements on fixed histories. Chat peak working set fell from 520.40 to 136.50 MiB while median latency rose from 2694 to 3338 ms. See [samples and limitations](../bench/README.md#weight-precision).
- Local only. Next M4.3 should test SIMD against both scalar paths with separate switches and tail coverage. Keep INT8 drift and stop changes visible.

### 2026-12-28 | M4.3 | Systems | VERIFIED LOCALLY

- Branch `systems/m4-simd` from local M4.2 9988b7b. Added optional AVX2 FP32 and INT8 projection kernels, runtime selection and tail checks. See D-M4.3. M4.2 reported merged by the maintainer.
- Windows x64 Clang 23.1.8 Release. `cmake --build build-m4 --parallel 3` then `ctest --test-dir build-m4 --output-on-failure` passed 5/5 including both real-weight SIMD comparisons. `python tools/compare_decoder.py build-m4/inferno_generate.exe --cache kv --threads 4 --simd` passed standard FP32 PyTorch checks for both prompts. The separate all-layer caveat remains.
- A second build with `-DINFERNO_AVX2=OFF -DINFERNO_OPENMP=OFF` passed 3/3 portable tests. An INT8 generation request with SIMD enabled returned scalar mode. Next run the eight-way M4.4 benchmark. Local only.

### 2026-12-28 | M4.4 | Systems | VERIFIED LOCALLY

- Tested M4.3 runtime 7a6de7c on branch `systems/m4-simd`. Ran `python bench/m4.py build-m4/inferno_generate.exe --threads 4 --runs 3` with system Python, NumPy and psutil. [Measurements and commands](../bench/M4.md) include per-trial timings and fixed-history logit checks.
- All 48 timed requests across eight configurations matched their same-precision controls. Recomputed medians, throughput, payload counts and top-1 matches from all 16 records. Four-thread AVX2 chat medians were 1,336 ms FP32 and 943 ms INT8. INT8 still changes two of 16 fixed-history predictions and the chat stop reason.
- M4 complete locally. Results cover two short fixture workloads on one host. Next M5 should establish the KV-only control, repeated-prefix traces, byte budget, forced eviction and output equivalence. Cross-request caching remains unimplemented.

### 2026-12-28 | M5.1 | Systems | VERIFIED LOCALLY

- Branch `systems/m5-prefix-cache` from local M4.4 b350586. Added immutable snapshots, isolated sessions and exact or extension reuse of a single prompt. No remote publication.
- `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 -R "prefix|scalar" --output-on-failure` passed 3/3. Both real models matched KV-only logits, IDs, stops and active bytes through repeats, extensions, reset and a separate session. Next index multiple snapshots and expose prefix mode through the CLI.

### 2026-12-28 | M5.2 | Systems | VERIFIED LOCALLY

- Branch `systems/m5-prefix-cache` from M5.1 521b33f. Added ordered longest-prefix matching, separate effective SIMD indexes, bounded admission, reset and a multiple-prompt wrapper. See D-M5.2 and the [session contract](CONTRACT.md#m5-prefix-sessions).
- `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 --output-on-failure` passed 8/8. FP32 and INT8 matched ordinary KV logits at every step in the C++ prefix tests. Rebuilt and ran `build-m4/inferno_tests.exe` with additional snapshot ownership and restore checks. `ctest --test-dir build-m4-portable --output-on-failure` passed 3/3 without AVX2 or OpenMP.
- Ran the README France/Italy/France example with `--offline --simd --threads 4`. It reused 0, 3 and 5 of 5 prompt tokens. Two identical INT8 requests with `--prefix-bytes 0` each reused zero positions and retained zero bytes.
- Local only. M5.3 should extend the logical cap with full metadata accounting, eviction policies and forced-eviction tests. No policy performance claims yet.

### 2026-12-28 | M5.3 | Systems | VERIFIED LOCALLY

- Branch `systems/m5-eviction` from local M5.2 641cb92. Added FIFO, LRU (default) and LFU, measured node charges, a cross-mode budget, request and session counters, and policy selection in C++ and both CLIs. See D-M5.3.
- Windows x64 Clang Release. `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 --output-on-failure` passed 9/9, including FP32 and INT8 step-logit comparisons after forced eviction. `cmake --build build-m4-portable --parallel 2` and `ctest --test-dir build-m4-portable --output-on-failure` passed 4/4 without AVX2 or OpenMP.
- The [six-request trace](CONTRACT.md#m53-eviction-and-accounting) with INT8 and 500,000 bytes peaked at 485,656 retained bytes. FIFO, LRU and LFU gave 3, 2 and 1 hits respectively with identical outputs. The README text example with `--offline --simd --threads 4` reused 0, 3 and 3 tokens and evicted twice.
- Local only. Admission scans all entries per victim. The budget excludes temporary work buffers. Next define and freeze M5.4 scoring, aging and ties before M5.5 workload comparisons.

### 2026-12-28 | M5.4.1 | Systems | VERIFIED LOCALLY

- Branch `systems/m5-overlap-scoring` from M5.3 b8810e1. Added [isolated retention scores](PREFIX_SCORING.md), a calibration helper, lazy demand decay and a shared endpoint-aware overlap calculation. No live policy or cache metadata changes.
- Windows Clang Release. `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 --output-on-failure` passed 10/10 including both model precisions. `cmake --build build-m4-portable --parallel 2` and `ctest --test-dir build-m4-portable --output-on-failure` passed 5/5 without AVX2 or OpenMP.
- `build-m4/inferno_score_tests.exe` matched exhaustive lookup on 114,688 candidates. Replayed the cost formula against archived M4 medians. Signed error on five-token prefill ranged from -9.68% to +14.29% across eight configurations calibrated at 37 tokens. No live eviction performance inference.
- Local only. M5.4.2 should attach demand to the selected policy, charge its storage, use configuration-specific past samples, advance a single request clock and rescore after every eviction. Validate partial-hit bias, long contexts and ranking overhead.

### 2026-12-28 | M5.4.2 | Systems | VERIFIED LOCALLY

- Branch `systems/m5-overlap-scoring` from local M5.4.1 7485a14. Connected the scorer to live eviction, C++ and both CLIs. LRU remains the default. See D-M5.4.2.
- Windows Clang Release. `cmake --build build-m4 --parallel 3` and `ctest --test-dir build-m4 --output-on-failure -E '^eviction$'` passed 9/9 including FP32 and INT8 parity. Corrected the synthetic helper to report reused tokens like the decoder. Rebuilt and ran `ctest --test-dir build-m4 -R 'eviction|prefix_score' --output-on-failure` (2/2), covering multi-victim rescoring, aging, calibration, reset and 8,191-token keys. All ten distinct tests passed. `cmake --build build-m4-portable --parallel 2` and `ctest --test-dir build-m4-portable --output-on-failure` passed 5/5 without AVX2 or OpenMP.
- `python bench/overlap.py build-m4/inferno_generate.exe --runs 3` matched all 120 prefix responses against KV-only controls. See [samples](../bench/m5-overlap.jsonl) and [trade-offs](PREFIX_SCORING.md#two-controlled-traces). The README eviction example using INT8, `--offline --simd --threads 4 --prefix-policy overlap` reused 0, 3 and 3 tokens with two evictions.
- Local only. Initial calibration can affect cross-mode ranking. The short traces demonstrate both a gain and a loss. Next run M5.5 correctness and workload comparisons with varied budgets, larger resident sets and longer prompts, measuring admission overhead separately from TTFT.

### 2026-12-28 | M5.4 | Experimental branch

- Prepared tested revisions 7485a14 and 88364a0 on `experiment/m5-overlap-eviction` for experimental review. Added the README notice and ran `git diff --check`. M5.5 workload validation remains open.
