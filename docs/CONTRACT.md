# M0 integration contract · v1

This is the initial implementation baseline for both tracks. Change it through the [decision log](DECISIONS.md) with a compatibility test. C++ can inspect weights, execute a decoder block and generate token IDs. Python provides the [checkpoint exporter](../tools/export_model.py), [reference generator](../tools/reference.py) and [generation comparison](../tools/compare_decoder.py).

## Model track handoff

1. For M1-block, start with the plain fixture below. Compare the first C++ decoder block at multiple token positions before stacking layers.
2. Use [HuggingFaceTB/SmolLM2-135M-Instruct at revision 12fd25f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Import `MODEL_ID` and `REVISION` from [tools/weights.py](../tools/weights.py) for the tokenizer, config and model. Check the architecture table in [PLAN.md](PLAN.md), tied embeddings, SiLU, bias-free projections and RoPE settings before conversion. Reject incompatible config. The writer validates names and shapes only.
3. The exporter reads the pinned Safetensors checkpoint directly and uses the existing writer. For a CPU PyTorch model, an alternative adapter can look like this (illustrative).

```python
from tools.weights import model_shapes, write_weights

def export(model, directory):
    state = model.state_dict()
    for name in set(state) - set(model_shapes()) - {"lm_head.weight"}:
        raise ValueError(name)
    def tensors():
        for name in model_shapes():
            tensor = state[name].detach().cpu().float().contiguous()
            yield name, tensor.shape, tensor.numpy().astype("<f4", copy=False)
    write_weights(directory, tensors())
```

4. Run the reference model on CPU in FP32, evaluation mode, eager attention, no sampling. Start with the public prompt `The capital of France is` as plain text, then a chat-template example. Record template choice, exact input IDs, positions, first-block outputs, last-position logits and eight greedy IDs or earlier EOS. Save regeneration commands, package versions and compact expectations. Keep raw tensors in ignored `artifacts/`.
5. Compare identical IDs first. Use elementwise `abs(actual - reference) <= atol + rtol * abs(reference)`. Start with atol 1e-6 and rtol 1e-5 for scalar operations, 1e-4 and 1e-4 for block outputs and logits. Report maximum absolute error and top-1 IDs. Investigate the first mismatch before changing tolerances. Differences in greedy continuations require comparing the last common input prefix.

## Python reference fixtures

Run [the reference generator](../README.md#generate-the-python-reference) from the repository root. To refresh the tracked example intentionally, run `python tools/reference.py --summary tests/reference/smollm2.json`. Keep the full arrays local.

The plain case encodes text without added special tokens. The chat case uses a single user message and the pinned tokenizer's chat template with `add_generation_prompt=True`. Use the saved IDs directly. Positions start at zero. Each greedy step recomputes the full prefix with caching disabled.

Each case has a local NumPy archive in `artifacts/reference/`. Let N be the prompt length and T the number of generated tokens including any EOS.

| Array | Shape | Meaning |
| --- | --- | --- |
| `input_ids`, `generated_ids` | N, T respectively | Prompt and continuation in order |
| `block_0`, `block_14` | N × 576 each | Residual stream after the indicated zero-based decoder block |
| `final_norm` | N × 576 | Prompt states after the final RMSNorm |
| `logits` | T × 49,152 | Row i scores the next token after the prompt and the first i generated IDs |

In the [compact JSON](../tests/reference/smollm2.json), rows and columns of `hidden_samples.values` follow the listed positions and columns. `first_token_top5` ranks the first row of logits. `greedy_logits[i]` is the score at `logits[i, generated_ids[i]]`. Compare token IDs exactly and FP32 samples using the tolerances above.

## On-disk format

Write into a new directory. Two files comprise one export. `manifest.tsv` is ASCII, one record per line, tab separated, no column titles. `weights.bin` is contiguous little-endian IEEE FP32 in manifest order. The first line identifies the immutable architecture profile, revision and dtype. Remaining lines give name, rows, columns, byte offset and byte length.

Example using the test profile:

```text
INFERNO1	fixture	v1	f32le
matrix	2	3	0	24
input	3	1	24	12
```

Production uses profile `smollm2-135m-instruct` with the full 40-character revision above. The 272 tensors contain 134,515,008 values (538,060,032 bytes). Use the exact Hugging Face names in `model_shapes()`. Store matrices as [out, in] without transposing. Vectors of length N are [N, 1] on disk. Reuse `model.embed_tokens.weight` for the output projection. No second copy of the tied head.

The reader requires a complete schema, contiguous byte ranges and exact file size. It checks layout, not weight provenance or numerical correctness. Only use trusted local exports. A quantized format will require a new contract.

## C++ boundary

Link against CMake target `inferno`. Include [weights.hpp](../include/inferno/weights.hpp) and [scalar.hpp](../include/inferno/scalar.hpp). Construct one `inferno::Weights` per loaded model. Call `weights.at(name)` for a read-only tensor view with rows, cols and data. Keep the owner alive and unmoved for the lifetime of all views.

```cpp
const auto q = weights.at("model.layers.0.self_attn.q_proj.weight");
std::vector<float> projected(q.rows);
inferno::matvec(q.data, normalized_hidden, projected);
```

The caller allocates output buffers. Use separate input and output buffers for matvec. RMSNorm accepts in-place activation storage with a separate scale. Softmax mutates one row of attention scores, permits negative infinity for masked entries and requires a finite maximum. Pass visible positions only when possible.

### Decoder block

[block.hpp](../include/inferno/block.hpp) exposes `embed_tokens(weights, ids)` and `decoder_block(weights, layer, hidden)`. Embeddings are contiguous FP32 rows in input order. Supply 1 to 8,192 IDs in [0, 49152). The block updates all rows in place, starting at position zero. Its layer index selects the corresponding tensor names in the loaded model. The M1 executable runs layer 0 only.

The `inferno_block` diagnostic takes a weight directory as its argument and reads a single whitespace-separated sequence of integer IDs from stdin until EOF. It prints one row of 576 space-separated values per token. See the [comparison instructions](../README.md#compare-the-first-c-decoder-block).

## M2 request interface

Run `inferno_generate WEIGHTS_DIR`. Python handles the tokenizer and applies special tokens once. The process loads weights once, reads one JSON object per line from stdin, and writes one object per line to stdout. Each request starts at position zero. Sampling is greedy. Set `cache` to `"kv"` for request-local state, `"prefix"` for [cross-request reuse](#m5-prefix-sessions), or `"off"` for full recomputation (default in C++ and JSON). The Python text wrapper explicitly selects `kv` by default. Empty prompts, IDs outside [0, 49152), nonpositive output limits and prompt plus output limits above 8192 return an `error` field. The process continues reading the next line.

Example request: `{"input_ids":[11,24,31],"max_new_tokens":8,"sampling":"greedy","cache":"off"}`.

The response contains `generated_ids` (including EOS 2 if selected), `stop_reason` (`eos` or `limit`), `prompt_tokens`, `reused_tokens` (zero outside prefix mode) and three durations. From the start of [generate](../include/inferno/decoder.hpp), `prefill_ms` measures through the first vocabulary projection and `ttft_ms` through first token selection. `decode_ms` measures subsequent steps. Timings exclude loading, tokenization, JSON processing and printing. The CLI returns one complete response per request.

### M3 cache fields

Pass `CacheMode::kv` after the trace argument to `generate`. The first evaluation fills all 30 layers. Subsequent evaluations use the previous generated ID at the next absolute position. Every layer stores its own rotated keys and unrotated values. Nothing persists after a request, even on error.

The JSON reply echoes `cache`. For P prompt tokens, G generated tokens and output limit L, `evaluated_tokens` is P + G - 1 with KV and G × P + G × (G - 1) / 2 without. The last generated ID is never fed back. `kv_tokens` counts live positions at completion, `kv_bytes` counts their FP32 payload at 46,080 bytes per position, and `kv_capacity_bytes` counts the reserved payload for P + L - 1 positions. All three are zero in off mode. These exclude scratch space, weights and allocator overhead. Only prefix sessions report nonzero reuse.

### M4 threading

The optional integer `threads` defaults to 1. It must be between 1 and `inferno::max_threads()`. The response reports the requested count and this upper bound as `threads` and `max_threads`. Invalid values return an error without changing subsequent requests. OpenMP may use fewer workers depending on its runtime settings. Builds with no OpenMP support accept only 1.

Pass the count as the last parameter of `generate`, `decoder_block` or `matvec`. It affects independent projection rows, including the tied output head. Each row keeps its original double-precision accumulation order. Matrices below 65,536 elements or with fewer rows than requested workers use the serial loop. No OpenMP settings are mutated between requests.

### Diagnostic traces

With `--trace NEW_FILE`, the process handles one request and writes contiguous little-endian FP32 values. The first 30 arrays each have shape [prompt length, 576] in layer order. The next array has the same shape after final RMSNorm. Each generated token then contributes one row of 49,152 logits. Trace I/O affects timings.

Running `tools/reference.py --all-layers` also saves `plain_blocks.npy` and `chat_blocks.npy` in the reference directory. Each contains all 30 raw prompt block outputs, including the last pre-normalization state captured at the input to the final norm. The comparison uses a temporary C++ trace, checks logits only through the last shared prefix on divergence, and always requires matching generated IDs and stop reasons.

## INT8 storage v2

The tab-separated header contains `INFERNO2`, profile, revision and `i8row-f32le`. Keep the v1 schema and tied embedding. Each tensor line contains eight tab-separated fields in this order.

```text
name  rows  cols  data_offset  data_bytes  dtype  scale_offset  scale_bytes
```

Offsets are absolute bytes in `weights.bin`. Entries follow manifest order without padding. Matrices use contiguous row-major signed `i8` codes in [-127, 127] followed immediately by one positive finite little-endian FP32 scale per row. Vectors use `f32le` with both scale fields zero. The loader validates exact shapes, data and scale ranges, codes and total file size.

For each row use scale = max(abs(row)) / 127, or 1 for an all-zero row. Round weight / scale to nearest with ties to even, clamp to [-127, 127] and reconstruct as code times scale. Reject nonfinite source weights and unrepresentable scales. Error statistics cover matrix elements only.

`Weights::quantized()` identifies the mixed format. `quantized_at(name)` returns borrowed codes and scales. `at(name)` accepts only FP32 tensors. Both views require the owner to stay alive. `bytes()` counts tensor payload including scales and excludes metadata and allocator overhead.

## M4.2 weight-only inference

The model directory selects precision for the lifetime of the CLI process. Successful generation replies include `precision` (`fp32` or `int8`) and `weight_bytes` (the loaded tensor payload including scales). KV bytes, scratch space and process overhead are separate.

For v2, embedding lookup expands only requested rows. Each projection reconstructs individual FP32 weights from signed codes and row scales during multiplication. The tied vocabulary head uses the same compressed table. Reductions use the FP32 path's double accumulator and return FP32. Activation, normalization, KV and trace formats stay unchanged. Both paths share the thread partitioning rules.

## M4.3 SIMD dispatch

The optional JSON boolean `simd` defaults to false. An explicit true requests AVX2 for attention projections, feed-forward projections and the tied output. The response includes `avx2_available` for this binary and host, plus `simd` for the effective mode. An unsupported request falls back to scalar. Non-boolean values are rejected. Thread count, precision and KV mode are independent.

The C++ matvec, decoder_block and generate APIs accept a trailing SIMD boolean after threads. Scalar reductions retain their order. SIMD accumulates eight lanes in double precision before a horizontal sum and scalar tail. Different reduction order can change rounding. Activations and row reconstruction stay FP32.

## M5 prefix sessions

Run `inferno_generate WEIGHTS_DIR [--prefix-bytes N] [--prefix-policy fifo|lru|lfu|overlap]` once per trusted stream. In C++ construct `PrefixSession session(weights)` and call `session.generate(ids, limit, threads, simd)` sequentially. Keep the same immutable weights alive throughout. Use one session per user, tokenizer/template revision and model. Start a fresh process or session when that context changes. The index separates effective scalar and AVX2 modes. Thread counts may vary because threads partition independent rows.

Send each object on its own line. The final control request clears both indexes. Ordinary KV and off requests leave the indexes untouched.

```jsonl
{"input_ids":[11,24,31,40],"max_new_tokens":2,"cache":"prefix"}
{"input_ids":[11,24,31,52],"max_new_tokens":2,"cache":"prefix"}
{"input_ids":[11,24,31,40],"max_new_tokens":2,"cache":"prefix"}
{"clear_prefix":true}
```

- The three requests reuse 0, 3 and 4 prompt tokens with sufficient space. Only completed prompt snapshots enter the index. Generated tokens are private to the active request. No data persists on disk.
- An exact hit restores the saved first logit row. When a new prompt ends inside a longer snapshot, the runtime restores all but its final token and evaluates that token to get the right logits. The new endpoint can then be cached. Matching always starts at token zero.
- `reused_tokens` counts actual restored positions. For prompt length P, reused count R and G generated tokens, `evaluated_tokens` equals P − R + G − 1. Live and reserved KV counters include restored positions. A full hit with one output evaluates zero new positions.
- `lookup_ms` and `restore_ms` are included in prefill and TTFT. `snapshot_ms` measures capture after prefill and before first selection. TTFT includes capture. After decoding, `admission_ms` covers bookkeeping, victim selection and insertion. It is separate from TTFT and decode time.
- `prefix_entries` and `prefix_bytes` describe retained snapshots after this request. `snapshot_saved` indicates a new insertion. Exact repeats do not duplicate entries. See the eviction rules below.
- Full-prompt `--trace` requires KV or off mode. The optional final C++ session callback receives the 49,152 logits at each generated step, including the first step on exact hits.

### M5.3 eviction and accounting

Choose the budget and policy once per process. In C++, use `PrefixSession session(weights, budget, EvictionPolicy::lfu)`. Defaults are 128 MiB and LRU. The scalar and AVX2 indexes share a single budget and logical clock. For a successful request, a partial or exact hit increments the chosen entry's frequency and updates its last use. Admission starts a new entry at zero observed hits. Overlap scoring also assigns one initial unit of demand. When a request both hits and inserts, the hit comes first.

| Policy | First victim | Tie-break |
| --- | --- | --- |
| FIFO | Oldest insertion | Unique insertion sequence |
| LRU | Oldest last use, counting admission as use | Oldest insertion |
| LFU | Fewest hits since insertion | Oldest last use, then oldest insertion |
| Overlap | Lowest demand-weighted marginal prefill time per retained byte | Oldest last use, then oldest insertion |

Select `EvictionPolicy::overlap` or `--prefix-policy overlap` for [M5.4 scoring](PREFIX_SCORING.md). The policy advances once per completed prefix request. It uses the first full prefill in each execution mode to scale costs until reset. Keep the thread count fixed for comparable timings. It recomputes scores from remaining residents after each eviction, before inserting the pending prompt.

At the end of a successful generation the session evicts as many entries as necessary before inserting a fitting snapshot. A zero budget disables retention. A snapshot larger than the entire budget is skipped without eviction. An oversized prompt may still reuse a smaller prefix. Active snapshots are protected by single-request execution. Recursive generation and clearing from a callback are rejected. Failed generation leaves usage, entries and counters unchanged.

**Response fields.** `prefix_policy` gives the active policy and `evictions` counts victims for this request alone. The cumulative `prefix_stats` object reports the following fields. C++ callers can read `session.stats()` between requests.

| Fields | Meaning |
| --- | --- |
| `hits`, `exact_hits`, `misses` | Any positive reuse counts as a hit. Exact hits are a subset. Other prefix requests are misses. |
| `prompt_tokens`, `reused_tokens` | Cumulative input and restored tokens. Divide restored by input for token reuse rate. |
| `evictions`, `evicted_bytes`, `skipped` | Entries removed, their total charge and skipped admissions including zero capacity. |
| `budget_bytes`, `peak_bytes` | Session limit and highest retained charge since reset. |
| `kv_bytes`, `token_bytes`, `logit_bytes`, `metadata_bytes` | Current retained byte breakdown. The sum equals top-level `prefix_bytes`. |

Each stored token uses 46,080 KV bytes and one integer ID. Each snapshot stores 196,608 bytes of FP32 logits. Metadata includes the full map-node allocation (snapshot, policy record, tree links and padding) and any spare vector capacity. Overlapping snapshots own their own copies. The cap covers retained entries. Model weights, fixed session state, allocator bookkeeping, the active request and the temporary admission candidate contribute separately to process memory. Top-level `kv_bytes` and `kv_capacity_bytes` measure active request KV. Clearing the session resets all totals and the peak, retaining the configured policy and limit.

**Example.** Start a fresh process per policy with `--prefix-bytes 500000`. Send the following request six times, replacing 11 with each successive ID in `[11, 22, 11, 33, 22, 33]`.

```json
{"input_ids":[11],"cache":"prefix","max_new_tokens":1,"simd":true}
```

| Policy | Reused tokens per request | Hits | Evictions |
| --- | --- | ---: | ---: |
| FIFO | 0, 0, 1, 0, 1, 1 | 3 | 1 |
| LRU | 0, 0, 1, 0, 0, 1 | 2 | 2 |
| LFU | 0, 0, 1, 0, 0, 0 | 1 | 3 |
| Overlap | 0, 0, 1, 0, 0, 0 | 1 | 3 |

This short trace checks the policy rules. It deliberately favors FIFO. Workload-level comparisons belong to M5.5.
