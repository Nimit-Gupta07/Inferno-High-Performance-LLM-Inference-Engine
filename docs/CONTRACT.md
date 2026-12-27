# M0 integration contract · v1

This is the initial implementation baseline for both tracks. Change it through the [decision log](DECISIONS.md) with a compatibility test. The executable today inspects weights. The checkpoint exporter is in [export_model.py](../tools/export_model.py). Generation and reference fixtures remain pending.

## Model track handoff

1. Create a branch from current main after checking issue #1 and open PRs. Claim M0-fixture. Suggested files: `tools/export_model.py`, `tools/reference.py`, `tests/reference/` and later `src/model/`.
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

## M2 request interface (planned)

Python handles the tokenizer and applies special tokens once. Feed one JSON object per line to a persistent decoder over stdin. Return one object per line on stdout, diagnostics on stderr. Start with greedy generation and a request-local cache only. Reject empty prompts, IDs outside [0, 49152), nonpositive output limits and prompt plus output limits above 8192. No state leaks between requests.

Example request: `{"input_ids":[11,24,31],"max_new_tokens":8,"sampling":"greedy","cache":"off"}`.

Required response fields: `generated_ids`, `stop_reason` (eos or limit), `prompt_tokens`, `reused_tokens`, `prefill_ms`, `ttft_ms`, `decode_ms`. On invalid input return an `error` field and continue. Keep the C++ forward pass directly callable for tests. Decide on a JSON parser before implementing transport.
