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
