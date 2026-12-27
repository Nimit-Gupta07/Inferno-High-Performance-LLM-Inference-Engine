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
