# M5.4 · Estimating the cost of evicting a prompt

The [scorer](../src/model/prefix_score.hpp) ranks resident snapshots by how much prefill work each one uniquely avoids per retained byte. It asks what the engine would have to recompute if this exact prompt returned immediately after eviction. Select `--prefix-policy overlap` or `EvictionPolicy::overlap` to use this score in a prefix session. LRU remains the default.

## Example

Consider three six-token snapshots of equal size and demand.

| Snapshot | Stored IDs | Best fallback if removed | Positions to evaluate |
| --- | --- | --- | ---: |
| A | 1 2 3 4 5 6 | First five positions from B | 1 |
| B | 1 2 3 4 5 7 | First five positions from A | 1 |
| C | 8 9 10 11 12 13 | None | 6 |

Either A or B ranks below C. If A leaves, B immediately loses its fallback. Recompute scores against the remaining set before choosing another victim. A list sorted once for the whole eviction batch could discard both A and B.

## Cost and demand

Let $L$ be the prompt length, $O$ the count actually reusable from the best alternative, $D=L-O$, and $M$ the entry's byte charge. The [runtime accounting rules](CONTRACT.md#m53-eviction-and-accounting) include KV, IDs, logits, index and policy metadata. Count each snapshot's own copies.

$$
\begin{aligned}
T(n) &= n(n+1)/2 \\
\Delta &= \max(0,\ aD + b[T(L)-T(O)] + h - rD)\\
S(t) &= F(t)\Delta/M
\end{aligned}
$$

- $a$ estimates projection time per position. $b$ estimates time per visible query/key position pair. Recomputing the final two positions of a six-token prompt costs 5 + 6 attention pairs because the suffix still attends to the retained rows.
- $h$ estimates the single vocabulary projection. Only the exact endpoint has the next-token logits, so any fallback must pay this cost once.
- $r$ estimates KV copy time per restored token. Keeping the exact entry restores D more rows than the fallback. The default is zero when no restore estimate is supplied. No snapshot insertion cost is included.
- $F(t)$ starts at 1 on admission. After $d$ successful prefix requests it decays by $2^{-d/64}$. Each exact or partial hit adds 1 after decay. Only the snapshot that supplied the rows receives credit. Reads of the score do not change history.

Evict the lowest score first. Break ties by older last use and then earlier insertion. Use one tick per successful prefix request, including misses. The existing M5.3 event counter can advance twice during a partial hit followed by admission, so it cannot serve directly as this request clock. A 64-request half-life is an initial choice. Demand measures recent activity, not a calibrated probability. Partial hits can overstate the future value of a long exact endpoint.

## Calibrating the coefficients

For the pinned 30-layer model, the default estimator counts multiply-accumulate operations (MACs).

| Work | MACs |
| --- | ---: |
| Seven projections per position across 30 layers | 106,168,320 |
| Attention scores and value mixing per causal pair across 30 layers | 34,560 |
| Final tied vocabulary projection once | 28,311,552 |

For a measured full prefill of N positions in P milliseconds, divide P by the sum of these counts weighted by $N$, $T(N)$ and 1, respectively. Multiply each count by the resulting milliseconds per MAC to obtain $a,b,h$. Use representative historical measurements with the same model, weight format, thread count and SIMD setting. Freeze them before comparing policies. Independent coefficients can also be supplied directly.

As a sanity check, the [M4 samples](../bench/m4-results.jsonl) give a median 37-token prefill of 748.5688 ms for four-thread INT8 AVX2. Using that calibration with zero restore cost gives estimated marginal costs of 25.33 ms for A and 125.25 ms for C. These numbers are model predictions. On the separate five-token prompt this calibration predicts 105.24 ms versus 104.52 ms recorded. Across all eight configurations, using each one's own 37-token median, signed errors on the five-token case ranged from −9.68% to +14.29%. This small check cannot establish accuracy for long contexts, restore costs or eviction outcomes.

A single common MAC scale cancels in relative rankings when restore cost is zero. With purely linear work, no overhead, no overlap and bytes proportional to length, the score reduces to decayed frequency ordering. The tests cover that limiting case.

## Live policy (M5.4.2)

The session fixes the model and weight format. The first successful prefix request in each effective execution mode is a full miss. Its prefill time less lookup time sets that mode's MAC scale until reset. When no positive duration is available, the fallback scale assigns 1 ms to a single-token prefill. Restore cost defaults to zero. Within one mode, the common scale cancels. Across modes, the initial measurement can change the ordering, particularly if the model is cold or the thread count later changes. Warm the model with KV requests and keep threads fixed for experiments.

Only successful prefix requests advance the clock, including oversized misses. Charge the selected source once for a partial hit and initialize any admitted suffix extension at the same tick. The pending prompt cannot serve as a fallback during eviction. Each removal triggers a fresh comparison if more space is needed. Scalar and SIMD entries compete for one budget but can only restore from their own index. Clearing the session discards history and both cost estimates.

## Lookup and validation

Search only the compatible token-ordered index. All keys sharing any given prefix are contiguous, so the predecessor and successor suffice after excluding the candidate. If a candidate is a strict prefix of a longer neighbor, only $L-1$ rows can be restored from that neighbor because the shorter endpoint lacks logits. A shorter neighbor can contribute its entire length. Equal keys are unique per index.

Given a resident iterator, scoring compares at most two neighbors and uses constant extra space. One full scan costs at most linear time in the sum of resident token counts. Re-evaluate after each removal. No per-snapshot score state is added to the three existing policies.

Run the [scoring tests](../tests/prefix_score.cpp) without model weights after configuring a build with testing enabled.

```sh
cmake --build build-m4 --target inferno_score_tests
ctest --test-dir build-m4 -R prefix_score -V
```

## Two controlled traces

Run `python bench/overlap.py build-m4/inferno_generate.exe --runs 3` on the Windows Release build with INT8 weights and four threads. The [script](../bench/overlap.py) uses one output token, a warmed model, an empty cache per trace and 1,450,000 bytes of capacity. A, B and C are the six-token prompts above. D is an unrelated six-token prompt. The [samples](../bench/m5-overlap.jsonl) were collected with AVX2. Every generation matched its KV-only control for output IDs and stop reason. Peak retention was 1,419,744 bytes.

Each trace begins with C, A, B, D. Admitting B credits A for five reused tokens. The cache holds only three prompts, so admitting D forces a choice. FIFO, LRU and LFU drop C. Overlap drops B because A can serve five of B's tokens. Only the fifth request changes between traces.

| Policy | C returns, tokens reused | C returns, median TTFT (ms) | B returns, tokens reused | B returns, median TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 0 | 78.260 | 6 | 0.213 |
| LRU | 0 | 111.783 | 6 | 0.210 |
| LFU | 0 | 103.873 | 6 | 0.167 |
| Overlap | 6 | 0.225 | 5 | 25.757 |

TTFT measures the fifth request only. Timing varies even for the same amount of work. Median admission time on D ranged from 0.157 to 0.199 ms across these runs, including staging, ranking, removal and insertion. Three residents are too few to isolate the cost of scanning. These traces illustrate the trade-off between preserving unique work and keeping the exact endpoint. They cannot establish an overall winner.
