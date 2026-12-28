# Inferno engineering plan

[Current work](PROGRESS.md) · [Decisions](DECISIONS.md) · [Handoff rules](../AGENTS.md)

## What we want to establish

Build a local, batch-one C++ decoder for a real pretrained language model. Keep the slow, simple execution path available as a correctness check. Measure three separate effects:

1. How much does retaining attention keys and values within one request improve decoding?
2. How do weight precision, CPU threads and vectorized kernels affect memory, numerical error and throughput?
3. When several prompts share an exact beginning, which eviction policy saves the most prefill time under a fixed byte budget?

The third question is the main experiment. A negative result is useful. For short prefixes, lookup and copying may cost more than recomputation. Report where reuse stops helping.

## Model and runtime boundary

Target [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). Pin an immutable model and tokenizer revision in M0. Validate the [configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json) at conversion and load time.

| Reference property | Expected value |
| --- | --- |
| Decoder layers / hidden width / FFN width | 30 / 576 / 1536 |
| Query heads / KV heads / head width | 9 / 3 / 64 |
| Vocabulary / maximum positions | 49,152 / 8,192 |
| RMSNorm epsilon / RoPE base | 1e-5 / 100,000 |
| Output projection | Tied to the token embedding table |

Read actual values from the pinned checkpoint. Reject unsupported layouts with a clear error. The model's maximum context is an upper bound. Test smaller contexts first and account for generated tokens.

**Python** prepares weights, applies the tokenizer and chat template, builds reference fixtures using Transformers in evaluation mode, decodes output IDs and runs benchmarks. **C++** loads weights, evaluates transformer layers, owns the KV state, samples tokens and emits timings. Keep Python and reference libraries outside timed inference. No external inference engine in the C++ forward pass.

### Integration contract for M0

Use the [v1 integration contract](CONTRACT.md) for the implemented weight layout and kernels. It also identifies the planned generation interface. See D-M0-v1 for the initial choices.

- **Files:** versioned manifest with model revision, architecture, tensor names, dimensions, dtype, byte offset and length. Start with little-endian, contiguous FP32 values and row-major linear weights in `[out, in]` order. Reference tied weights once. Validate bounds, dimensions and missing tensors. Add scale metadata for INT8 later.
- **Requests:** a nonempty list of token IDs, output limit, sampling options and optional cache settings. Apply special tokens exactly once in Python. Reject out-of-range IDs and context overflow before allocating cache space.
- **Outputs:** generated IDs, stop reason, prompt length, reused token count, prefill time, first-token time, decode time and cache counters. Expose last-position logits in test mode. Keep diagnostics separate from machine-readable output.
- **Fixture:** one synthetic matrix with known output and one short, public prompt with exact input IDs, selected layer values, final logits and greedy IDs. Record revision, command and tolerances before optimizing. Keep large artifacts local and commit regeneration scripts.
- **Process lifetime:** one engine instance handles an ordered list of independent requests for cache experiments. Clear request state between prompts. Only explicitly retained prefix state survives.

Suggested ownership boundaries are `tools/` and `src/model/` for model work, `src/runtime/`, `src/kernels/` and `bench/` for systems work. Agree on shared headers and fixtures together. These paths are proposals until created.

## Two-day implementation sequence

The order expresses dependencies. The time boxes are targets for two contributors. Both tracks can work with synthetic inputs before the full model loads.

| ID | Window | Model and inference track | Systems and optimization track | Evidence required to close |
| --- | --- | --- | --- | --- |
| M0 | Day 1, start | Pin revision, export fixture and weights | Set up portable build, loader and tensor checks | Read the same fixture in both languages, reject a truncated file |
| M1 | Day 1, first half | Implement embeddings, one decoder block and reference comparisons | Provide scalar matrix-vector, dot product, normalization and softmax tests | Compare one block at multiple positions and locate any first mismatch |
| M2 | Day 1, second half | Stack layers, final norm, tied output, greedy loop and EOS handling | Wire CLI, uncached timing and clean-build instructions | Generate locally and compare full logits and next tokens with Python |
| M3 | Day 1 close / Day 2 start | Check position offsets, masks and cached versus full logits | Allocate per-layer K/V, append once per token, reset safely | Same greedy sequence with cache on and off, plus decode baseline |
| M4 | Day 2 | Add optional weight-only INT8 and measure drift | Profile hot kernels, test threading and SIMD separately | Record footprint, quality and speed for each completed variant |
| M5 | Day 2 | Build repeated-prefix traces and verify output equivalence | Implement byte-bounded reuse, eviction and counters | Replay identical traces, force eviction and prove the cap holds |
| M6 | Day 2 close | Verify demo from clean checkout and document limitations | Run controlled comparisons and summarize results | Reproducible commands, raw summary, hardware details and correctness checks |

After M3, M4 and M5 are independent. Protect time for the shared-prefix experiment. If behind, keep FP32, greedy generation, ordinary KV caching, a no-reuse control and one bounded LRU policy. Defer extra kernels, sampling modes and policy variants before giving up correctness checks. Label anything unmeasured as pending.

## Implementation notes and tests

### M1–M2 · Reference decoder

For each block, normalize the residual stream with RMSNorm, project Q/K/V, rotate Q and K using the absolute token position, and apply scaled causal attention. Three query heads share each KV head. Use a stable softmax over visible positions only. Project attention output and add the residual. Apply the second RMSNorm, then the SwiGLU feed-forward path and residual. Finish with the final RMSNorm and vocabulary projection.

Start with full-prefix recomputation. Test a single token, a multibyte text prompt, repeated IDs, several prompt lengths, EOS and the context boundary. Compare intermediate values and last-position logits on identical input IDs. Record max absolute error, relative tolerance and top-1 agreement. Investigate close ties explicitly. Add temperature and seeded top-k sampling only after greedy checks pass.

### M3 · Request-local KV cache

Store rotated K and unrotated V for each layer and KV head. During prefill, process the prompt. During decode, append only the new position and attend to valid past and current positions. Test incremental versus full evaluation at each step, including a reset between unrelated prompts.

With FP32 K/V the raw storage per token is `2 × 30 × 3 × 64 × 4 = 46,080 bytes`. A fully populated 8,192-token sequence would need 360 MiB for K/V alone. Track allocated capacity separately from live tokens. Weight-only INT8 does not shrink this cache.

### M4 · CPU optimization

Profile first. Keep a scalar fallback and allow independent switches for thread count, SIMD and quantization. Compare each kernel with its scalar output, including non-vector-width tails. Split independent output rows across workers and check that startup and synchronization costs do not dominate small workloads.

INT8 baseline (D-M4.2) uses one symmetric scale per weight row, explicit zero-row handling, FP32 activations and FP32 weight reconstruction with the existing double accumulator. Keep norms in FP32. Record exactly which matrices were converted, scale overhead and runtime memory. Compare logit drift and top-1 agreement on fixed input IDs before reporting speed. Do not infer a speedup from file size.

### M5 · Reuse across requests

Start with immutable snapshots at selected token boundaries, then consider block sharing if copies dominate. A cached prefix must match the exact token IDs beginning at position zero. Namespace entries by model revision, tokenizer/template revision, weight format and compatible KV layout. Verify tokens after hash lookup. Never reuse across unrelated users or trust boundaries.

Example: after processing `[11, 24, 31, 40]`, retain a snapshot for `[11, 24, 31]`. For `[11, 24, 31, 52]`, restore three positions and process 52 at position 3. A prompt beginning `[11, 25]` cannot reuse that snapshot. On an exact full hit, restore saved next-token logits or recompute the last token from a shorter prefix.

1. Find the longest valid stored prefix. Restore it without mutating shared data. Process the suffix with correct positions.
2. Charge retained K/V, token IDs, metadata and any saved logits to the prefix budget. Count shared storage once. Report active request buffers and total process memory separately.
3. Before insertion, evict eligible entries until the new one fits. Skip oversized entries and bypass insertion if every candidate is in use. A zero budget disables shared reuse.
4. Compare FIFO, LRU and LFU with deterministic ties. The [M5.4.1 scoring model](PREFIX_SCORING.md) ranks estimated marginal prefill milliseconds saved per retained byte, weighted by recent reuse. M5.4.2 exposes it as the opt-in `overlap` policy and compares short forced-eviction traces. Use only past observations.
5. Test divergent suffixes, exact hits, collisions, cache reset, configuration changes, forced eviction, zero capacity and oversized entries. Compare every result with ordinary KV-only execution in the same precision. Assert the byte limit after each operation.

## M6 · Benchmark protocol

- **Controls:** uncached FP32, request-local KV only, then KV plus each prefix policy. Vary INT8, thread count and SIMD one at a time. Keep model revision, input IDs, output length and hardware fixed for each comparison.
- **Workloads:** unique prompts, one hot shared document, skewed reuse across several documents, and a rotating set larger than the budget. Use synthetic or public text. Save the generator seed, request order, prefix lengths and budget in bytes. Include cold and warm runs separately.
- **Timing:** measure from receipt of token IDs to first emitted token, including lookup and restore. Report model loading and tokenization separately. Measure prefill tokens/s on processed tokens, decode tokens/s after the first token, and end-to-end request latency. Use a monotonic clock and repeat full traces with reset state. Report sample count, median and p95 when supported by enough observations.
- **Cache metrics:** requests with any reuse / requests, reused prompt tokens / total prompt tokens, evictions, peak retained bytes and peak process memory. A high request hit rate can hide very short matches.
- **Evidence:** record commit, CPU model, OS, compiler and flags, thread count, precision, model revision, workload, repetitions and commands. Keep a compact CSV or JSON summary plus a table of baseline-relative latency and output checks. Remove usernames, hostnames and absolute paths.
- **Release check:** reproduce one prompt and one eviction trace from a clean checkout. Include a failing or neutral case if a policy loses. Never present targets or illustrative numbers as measured results.

GPU execution, continuous batching, production serving, training and broad model support are outside this sprint.
