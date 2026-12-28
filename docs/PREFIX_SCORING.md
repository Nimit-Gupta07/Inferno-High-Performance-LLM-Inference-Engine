# M5.4.1 · Estimating the cost of evicting a prompt

The [scorer](../src/model/prefix_score.hpp) ranks resident snapshots by how much prefill work each one uniquely avoids per retained byte. It asks what the engine would have to recompute if this exact prompt returned immediately after eviction. Live policy selection and timing experiments belong to M5.4.2. The CLI still supports FIFO, LRU and LFU.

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

## Lookup and validation

Search only the compatible token-ordered index. All keys sharing any given prefix are contiguous, so the predecessor and successor suffice after excluding the candidate. If a candidate is a strict prefix of a longer neighbor, only $L-1$ rows can be restored from that neighbor because the shorter endpoint lacks logits. A shorter neighbor can contribute its entire length. Equal keys are unique per index.

Given a resident iterator, scoring compares at most two neighbors and uses constant extra space. One full scan costs at most linear time in the sum of resident token counts. Re-evaluate after each removal. No per-snapshot score state is added to the three existing policies.

Run the [scoring tests](../tests/prefix_score.cpp) without model weights after configuring a build with testing enabled.

```sh
cmake --build build-m4 --target inferno_score_tests
ctest --test-dir build-m4 -R prefix_score -V
```
