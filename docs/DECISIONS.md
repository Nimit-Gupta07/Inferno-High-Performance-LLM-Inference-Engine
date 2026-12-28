# Decision log

[Plan](PLAN.md) · [Progress](PROGRESS.md)

Append entries chronologically. Use a unique ID such as `D-M0-loader-v1`. **Baseline** means the initial project direction. **Proposed** is open for review. **Accepted** records a settled choice with a link to its basis. Use a later entry to reject or supersede an earlier one. Implementation status belongs in the progress log.

## D-001 · Local CPU decoder · Baseline · 2026-12-26

Build Inferno around SmolLM2-135M-Instruct. Implement the transformer forward pass and generation in C++. Use Python for conversion, tokenization, reference evaluation and benchmarking. A small fixed target keeps the first implementation testable and isolates the cost of CPU kernels. Revisit broader model support only after a reproducible baseline.

## D-002 · Cache experiment · Baseline · 2026-12-26

Separate within-request KV retention from cross-request prefix reuse. Compare the latter with an ordinary KV-only baseline under identical requests and an explicit memory cap. This isolates the benefit of sharing from the benefit of incremental decode. Keep FIFO, LRU, LFU and a cost-aware policy as comparison targets. Report incomplete variants honestly.

## D-003 · First integration contract · Proposed · 2026-12-26

Start with FP32 row-major weights, a versioned manifest and a token-ID boundary between Python and C++. This adds conversion work but lets both tracks debug a small fixture independently. Before accepting, pin the model revision, choose the manifest parser and transport, settle compiler/build requirements and record numerical tolerances. See M0 in the [plan](PLAN.md).

## D-004 · Snapshot granularity and policy · Proposed · 2026-12-26

Start with immutable prefix snapshots and deterministic LRU. Copying is easier to test but can erase savings on short inputs. Benchmark restore time, count retained bytes and decide whether shared blocks are justified. Freeze the custom policy formula and trace generator before comparing final results.

## Template for new entries

```md
## D-<task>-<topic> · Short title · Proposed / Accepted / Rejected / Superseded · YYYY-MM-DD
- Context and constraint:
- Choice and alternatives considered:
- Trade-off and expected effect:
- Evidence or review link:
- Supersedes / affected tasks:
```

## D-M0-v1 · Systems baseline · Accepted for initialization · 2026-12-26

- Supersedes the open layout and build choices in D-003. This is the starting implementation for independent work. Model-side verification is pending.
- Pin model and tokenizer to `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Use C++20 spans, CMake 3.20+, Python 3.9+ and no external runtime dependencies for the first tests.
- Store FP32 in contiguous row-major order with a versioned TSV manifest. A fixed profile keeps parsing and validation small. Supporting another architecture requires an explicit schema change.
- Keep scalar math as the reference for later optimized paths. The [contract](CONTRACT.md) defines initial tolerances and the proposed JSON Lines interface. Transport implementation and real-model parity remain open.
- Evidence: [systems task #1](https://github.com/Nimit-Gupta07/Inferno-High-Performance-LLM-Inference-Engine/issues/1), scalar and interchange tests. Affects M0-contract, M0-loader, M0-fixture and M1-kernels. D-004 remains proposed.

## D-M0-reference · Reference data for decoder comparisons · Accepted · 2026-12-27

- For M0-fixture, use the original pinned checkpoint with CPU FP32 eager attention, one thread and full prefix recomputation. This keeps the expected values independent of the Inferno exporter and any cache implementation.
- Commit exact IDs and sampled scores and states for two public prompts. Regenerate full arrays locally for elementwise comparisons. The samples help locate mismatches but cover only selected coordinates.
- [Fixture format](CONTRACT.md#python-reference-fixtures) and [recorded outputs](../tests/reference/smollm2.json) support M1-block and M2.

## D-M1-block · Full prefix evaluation · Accepted · 2026-12-27

- Use the existing scalar kernels and process prompt rows in order. Retain rotated keys and unrotated values only for this block call. Once the current row has supplied its key and value, later positions can safely use those buffers while the residual stream is updated in place.
- The [diagnostic](../tools/block.cpp) emits FP32 values with round-trip precision. Python owns the reference archives and the comparison, so the C++ library needs no NumPy reader. M2 can call the same [block function](../include/inferno/block.hpp) with successive layer indices.

## D-M2-decoder · Uncached generation and diagnostics · 2026-12-27

- Recompute the prefix per step. Use FP32 storage and double accumulation in scalar dot products to reduce [observed drift through the stack](PROGRESS.md). This choice may affect throughput and changes the scalar baseline for future comparisons.
- Keep nlohmann/json in the CLI target only. The [C++ API](../include/inferno/decoder.hpp) accepts token IDs and optionally streams diagnostic tensors. The [trace format](CONTRACT.md#diagnostic-traces) allows full comparison without saving weights or large outputs in Git.

## D-M3-kv · Request-scoped FP32 state · Accepted · 2026-12-28

- Retain one bounded buffer per layer for a single generation call. Allocate for the prompt plus at most limit minus one feedback tokens. Only initialized rows through the current absolute position participate in attention.
- The text wrapper enables KV by default. Preserve full-prefix execution for direct C++ and JSON callers and the reference comparator unless explicitly enabled. The same block math serves both modes.
- [Trace parity](../tests/cache.py) and the [memory contract](CONTRACT.md#m3-cache-fields) cover local reuse. Shared prefix storage and eviction remain separate work under D-004.

## D-M4-threads · Parallel projection rows · Accepted · 2026-12-28

- A local timing probe on M3 attributed about 834 of 839 ms to 2,528 matvec calls on the cached five-token plain prompt with eight generated IDs. That observation motivated parallelizing matrix rows before changing arithmetic.
- Use optional OpenMP static row scheduling. Each worker owns its output rows. Retain FP32 storage and double accumulation within each row. The small-matrix cutoff is a conservative heuristic. Threading is independent of caching.
- Keep one thread by default because thread availability, scheduling costs and bandwidth differ across CPUs. Expose an explicit request setting and reject unsupported counts. See the [measurement protocol](../bench/README.md). SIMD and weight quantization remain open.

## D-M4.1 - Row-scaled INT8 storage - 2026-12-28

- Convert locally from the validated v1 export in chunks of up to 1,024 rows. Quantize all 210 attention and MLP matrices plus the tied vocabulary matrix once. Preserve all 61 normalization vectors in FP32. Activations and KV storage stay unchanged.
- Use a separate [v2 layout](CONTRACT.md#int8-storage-v2) and typed accessors. Keep codes compressed in memory and copy scales into aligned float storage even when a payload offset is unaligned. Leave FP32 kernels intact. M4.2 must handle both embedding lookup and tied output projection before enabling generation.

## D-M4.2 - Direct INT8 inference - 2026-12-28

- Select matrix precision from the model manifest once per loaded model. Reconstruct individual FP32 weights in the projection loop. Reuse the established double reduction order for comparison with an explicitly expanded model. This updates the original M4 proposal for FP32 accumulation. Moving the scale outside the dot product would change rounding.
- Keep the existing FP32 request interface, including KV mode and independent thread count. Only the test oracle expands a whole model to disk.
- Test arithmetic against reconstructed weights first. Measure loss against original FP32 separately, feeding FP32 histories after any greedy disagreement. Keep unforced continuations and stop reasons for both formats. Exclude diagnostics from latency samples.

## D-M4.3 - Optional AVX2 projections - 2026-12-28

- Compile only the specialized translation unit for AVX2. Check host support from baseline code before dispatching. Leave the scalar path enabled by default and expose the effective choice to callers.
- Keep the M4.2 row reconstruction and double accumulation. Split each eight-element group across two double vectors. Handle incomplete rows without padding or overreads. Keep attention scores and RMSNorm on their existing path.
- Compare SIMD with scalar at the same precision. Require identical greedy IDs and stops on the fixtures, and use the existing absolute and relative tolerances of 1e-4 on traced values.

## D-M5.1 - Session-owned snapshots - 2026-12-28

- Keep cross-request state in an explicit single-user PrefixSession bound to one immutable model. Preserve standalone generation and its diagnostic trace. A session callback receives only the per-step logits.
- Copy all live prompt keys and values before feedback. Include next-token logits for exact repeats. Commit the snapshot after successful completion and always restore into fresh request-local buffers. Preserve absolute positions via the restored layer length.

## D-M5.2 - Token-ordered snapshot lookup - 2026-12-28

- Use ordered sets over the exact ID sequences for each effective SIMD mode. In lexicographic order all sequences sharing a prefix are contiguous. The lower bound and its predecessor suffice to find a longest common prefix. No hash-collision assumption is needed. With N snapshots and at most P tokens per comparison, lookup takes O(P log(N + 1)) before restore.
- A shorter incoming prompt can reuse all but its last token unless an exact snapshot supplies its own next-token logits. This avoids storing a full vocabulary distribution for every possible boundary.
- Bound snapshot admission to 128 MiB by default, configurable at construction. Until M5.3, preserve existing entries and bypass insertion when full. The cap covers logical snapshot storage. Measure total process memory separately. See the [accounting contract](CONTRACT.md#m5-prefix-sessions).

## D-M5.3 - Budgeted eviction - 2026-12-28

- Supersedes the full-cache bypass in D-M5.2. Default to LRU per D-004 and select FIFO or LFU at session creation. Keep one budget and one logical event clock across the scalar and AVX2 indexes. Only the selected snapshot receives credit for positive token reuse. Use insertion order to resolve remaining ties after each policy's primary rules.
- Track vector capacity and measure the map allocator's per-node request. Stage a detached candidate so its complete charge is known before removing any entry. A successful generation releases its read access before eviction. Block reentrant generation and reset calls during callbacks. A candidate that cannot fit alone never displaces a resident snapshot.
- Keep victim ranking in `PrefixStore::precedes`, separate from lookup and accounting. Scan both indexes once per required victim. This takes O(N) per eviction without another persistent ordering index. Measure `admission_ms` on larger workloads before adding more metadata. M5.4 can extend the usage record and ranking function.
- See the [session contract](CONTRACT.md#m53-eviction-and-accounting) for hit semantics, memory exclusions and deterministic tie-break rules.

## D-M5.4.1 - Overlap-aware retention score - 2026-12-28

- Fix the scoring rule before policy trials. Predict the cost of a future exact request for each retained prompt, assuming the other resident snapshots remain. Count only compatible neighbors in the same execution-mode index. Recompute after each removal. Admission and live victim selection remain M5.4.2 work.
- Model token projections and causal attention pairs separately. Charge one output projection when the exact endpoint is lost. Subtract incremental KV restore time and clamp negative benefits to zero. Use configuration-specific prior measurements to scale SmolLM2 multiply-accumulate counts to milliseconds. Keep a fixed calibration during a comparison.
- Use one tick per successful prefix request. Start with one unit of demand at admission. Each positive reuse adds one unit to the selected entry after exponential decay with a 64-request half-life. This is a heuristic prior and half-life. Count partial hits once. No updates on lookups, failed requests or eviction scans.
- Divide decayed demand times marginal milliseconds by the measured retained entry charge. Lower scores leave first. Resolve equal scores by older last use and then earlier admission. This score approximates demand using past events. It makes no claim of optimality or improvement over the M5.3 policies.

## D-M5.4.2 - Live overlap-aware eviction - 2026-12-28

- Implement D-M5.4.1 as the opt-in `overlap` policy. Keep LRU as the default. The session policy is fixed, so the demand record uses the same storage as the three classic history fields. The allocator still measures the whole node.
- Use the first successful full miss per effective execution mode to calibrate the fixed weight format. Subtract lookup time and use zero restore cost. Keep the initial scale until clear, including across changes in thread count. With one mode, the scale cancels. Mixed-mode results can depend on warmup and the initial thread count. Use fixed threads and warmed weights for comparisons.
- Record the source hit before ranking. Advance once per successful request, including skips, and rescan after each victim with the candidate still outside the index. The [two controlled traces](PREFIX_SCORING.md#two-controlled-traces) show why the choice depends on subsequent requests. Keep broad workload evaluation separate.
