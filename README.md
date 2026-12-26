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

The first milestone is a reproducible CPU baseline. Build and run commands will be added here when verified from a clean checkout.
