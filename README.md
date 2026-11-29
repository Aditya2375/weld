# Weld

When a tensor library is lazy, it builds a graph of operations first and decides afterwards how many GPU kernels to launch. Weld is a small version of that idea: a lazy tensor graph, three kernel-fusion policies, and a cost model, measured on six workloads for kernels launched, bytes moved, arithmetic repeated and float32 error. **No GPU, no network access, zero runtime dependencies, runs in the browser.**

**Live:** https://aditya2375.github.io/weld/

![status](https://github.com/Aditya2375/weld/actions/workflows/ci.yml/badge.svg)

## What this is

[tinygrad](https://github.com/tinygrad/tinygrad) (MIT, Copyright (c) 2024, the tiny corp) describes its design as a frontend that builds a graph, a scheduler that breaks the graph into kernels, a lowering step, and an execution engine ([developer docs](https://github.com/tinygrad/tinygrad/blob/master/docs/developer/developer.md)). Weld is an original, small study of the scheduler step. It does not use tinygrad's code, is not affiliated with it, and says nothing about tinygrad's speed.

- **Graph.** `docs/graph.js`: leaves, constants, unary and binary elementwise ops, sum and max over the last axis, and views (permute, add or drop a size-1 axis, broadcast). A matmul is a broadcast multiply followed by a sum.
- **Lowering and interpreter.** `docs/kernel.js`: a stored node becomes a kernel, a flat list of loads and arithmetic. Everything else is inlined into the kernels that read it. A plain interpreter runs the kernels and counts what it executes.
- **Policies.** `docs/plan.js`: **eager** stores every op. **elementwise** fuses chains of elementwise ops but stores a reduce's input. **full** also folds the elementwise ops under a reduce into the reduce kernel; a node that feeds several kernels is recomputed in each. **greedy** starts from full and stores a shared node whenever the cost model says that is cheaper.
- **Cost model.** cost = arithmetic ops + price x (element loads + stores) + 2,000 x kernels, with the price at 0.5, 2, 8 or 32 ops per memory access. It is a model. No device was measured. The reference answer to "what is the best schedule" is found by trying every subset of the shared nodes.
- **Reference.** `docs/ref.js`: a separate float64 evaluator that keeps every intermediate. Kernels hold float32 buffers.
- **Workloads.** `docs/workloads.js`. Dev: mlp, layernorm, softmax. Held-out, defined with them but never used to change a policy or the cost model: attention, adam, gated.

What is not here: fusing work after a reduce into the reduce kernel (a reduce always writes a buffer and its consumer starts a new kernel), kernel-shape search, gradients, reduce axes other than the last, a real device, and any timing. An interpreter in a browser says nothing about a GPU, so no time is reported.

## Run it

Needs Node 20 or newer.

```bash
git clone https://github.com/Aditya2375/weld && cd weld
make test            # unit, parity locks, static checks
make serve           # http://localhost:8000
npm ci --ignore-scripts && npx playwright install chromium && make browser-test   # optional browser E2E
```

```js
import * as E from "./docs/eval.js";
const m = E.run("softmax", "full").m;   // 64 rows of 256
console.log(m.kernels, m.bytes, m.ops);   // 3 263424 114688
console.log(E.kernelText("softmax", "full"));   // the three kernels, as text
```

## Results

Computed by `docs/eval.js`, locked in `tests/parity.mjs`, and recomputed live on the Results tab (a browser test compares every table to the Node numbers). Counts are exact: the interpreter's executed counts equal the counts read off the kernels, for every workload and policy.

### Read this first: what is by construction

Fewer kernels and fewer stored intermediates follow from fusing. A fused kernel that reads a shared node twice computes it twice. The tables show how large each effect is on these six workloads, which one is a surprise, and where the cost model chooses to stop fusing.

### 1. Every policy on every workload

| Set | Workload | Policy | Kernels | Stored intermediates | Intermediate KB | Bytes moved KB | Ops (thousands) | Loads (thousands) |
|---|---|---|---|---|---|---|---|---|
| Dev | mlp | eager | 12 | 11 | 1184 | 2472.5 | 565.2 | 843.8 |
| Dev | mlp | elementwise | 3 | 2 | 1040 | 2136.5 | 565.2 | 794.6 |
| Dev | mlp | full | 2 | 1 | 16 | 88.5 | 565.2 | 532.5 |
| Dev | mlp | greedy | 2 | 1 | 16 | 88.5 | 565.2 | 532.5 |
| Dev | layernorm | eager | 11 | 10 | 257.5 | 773 | 114.9 | 180.5 |
| Dev | layernorm | elementwise | 4 | 3 | 64.5 | 387.3 | 213 | 147.5 |
| Dev | layernorm | full | 3 | 2 | 0.5 | 259.3 | 213 | 131.1 |
| Dev | layernorm | greedy | 3 | 2 | 0.5 | 259.3 | 213 | 131.1 |
| Dev | softmax | eager | 5 | 4 | 128.5 | 513 | 81.9 | 114.7 |
| Dev | softmax | elementwise | 4 | 3 | 64.5 | 385 | 81.9 | 98.3 |
| Dev | softmax | full | 3 | 2 | 0.5 | 257.3 | 114.7 | 98.3 |
| Dev | softmax | greedy | 3 | 2 | 0.5 | 257.3 | 114.7 | 98.3 |
| Held-out | attention | eager | 11 | 10 | 152.3 | 324.5 | 72.7 | 108.5 |
| Held-out | attention | elementwise | 8 | 7 | 140.3 | 300.5 | 88.1 | 120.8 |
| Held-out | attention | full | 4 | 3 | 4.3 | 36.6 | 155.6 | 119.8 |
| Held-out | attention | greedy | 6 | 5 | 12.3 | 44.5 | 88.1 | 88.1 |
| Held-out | adam | eager | 12 | 9 | 144 | 448 | 49.2 | 65.5 |
| Held-out | adam | elementwise | 3 | 0 | 0 | 160 | 49.2 | 28.7 |
| Held-out | adam | full | 3 | 0 | 0 | 160 | 49.2 | 28.7 |
| Held-out | adam | greedy | 3 | 0 | 0 | 160 | 49.2 | 28.7 |
| Held-out | gated | eager | 14 | 13 | 289 | 770.5 | 90.3 | 131.3 |
| Held-out | gated | elementwise | 3 | 2 | 32.3 | 225 | 122.9 | 57.3 |
| Held-out | gated | full | 2 | 1 | 0.3 | 161 | 122.9 | 49.2 |
| Held-out | gated | greedy | 2 | 1 | 0.3 | 161 | 122.9 | 49.2 |

Bytes moved counts each buffer once for each kernel that reads it, plus every output written. Greedy uses the default cost model (memory access = 8 ops, launch = 2,000 ops).

### 2. Fusion against eager

| Workload | Kernels: eager -> elementwise -> full | Bytes moved, full / eager | Loads, full / eager | Ops, elementwise / eager | Ops, full / eager |
|---|---|---|---|---|---|
| mlp | 12 -> 3 -> 2 | 0.04 | 0.63 | 1 | 1 |
| layernorm | 11 -> 4 -> 3 | 0.34 | 0.73 | 1.85 | 1.85 |
| softmax | 5 -> 4 -> 3 | 0.5 | 0.86 | 1 | 1.4 |
| attention | 11 -> 8 -> 4 | 0.11 | 1.1 | 1.21 | 2.14 |
| adam | 12 -> 3 -> 3 | 0.36 | 0.44 | 1 | 1 |
| gated | 14 -> 3 -> 2 | 0.21 | 0.37 | 1.36 | 1.36 |

Full fusion cuts kernels on every workload and moves between 4% (mlp) and 50% (softmax) of eager's bytes. The price is repeated arithmetic: layernorm, softmax, attention and gated do more ops than eager (layernorm 1.85x, softmax 1.40x, attention 2.14x, gated 1.36x). Attention is the surprise: full fusion loads 1.10x as many elements as eager, because the kernel for the second matmul absorbs the whole softmax, and a softmax element depends on a row and a column but not on the output feature, so each one is recomputed once for each of the 16 output features. That kernel loads 81,920 elements, against 49,152 for eager's two kernels for the same matmul (read off the printed kernels). The other five workloads load fewer elements.

### 3. The matmul product buffer

| Workload | Matmul | Product buffer KB | Eager | Full | Loads by a fused product (2 x M x N x K), thousands |
|---|---|---|---|---|---|
| mlp | 32x64 @ 64x128 | 1024 | stored | inlined | 524.3 |
| attention | 32x16 @ 16x32 | 64 | stored | inlined | 32.8 |
| attention | 32x32 @ 32x16 | 64 | stored | inlined | 32.8 |

Eager stores the whole M x N x K product of each matmul. In the mlp that buffer is 1024 KB of the 1184 KB eager stores in intermediates. Fusing it into the sum never stores it.

### 4. Numerical error against a float64 reference

| Workload | Eager error | Elementwise error | Elementwise vs eager | Full error | Full vs eager |
|---|---|---|---|---|---|
| mlp | 9.5e-8 | 7.1e-8 | differs | 6.1e-8 | differs |
| layernorm | 1.1e-7 | 4.8e-8 | differs | 4.8e-8 | differs |
| softmax | 7.3e-8 | 7.3e-8 | differs | 6.7e-8 | differs |
| attention | 8.4e-8 | 6.3e-8 | differs | 4.3e-8 | differs |
| adam | 5.5e-8 | 5.5e-8 | differs | 5.5e-8 | differs |
| gated | 1.1e-7 | 4.3e-8 | differs | 4.1e-8 | differs |

Error is the largest absolute difference over the largest absolute value. Fused results are not bit-identical to eager and are no worse: full fusion's error is below eager's on five workloads and equal on adam. The explanation, checked in `tests/unit.mjs`: arithmetic inside a kernel runs in float64, and only stored buffers are rounded to float32. If every op is rounded to float32, eager, elementwise and full agree bit for bit on all six workloads.

### 5. Modeled cost against the best choice of shared nodes

| Set | Workload | Memory access costs (ops) | Eager | Elementwise | Full | Greedy |
|---|---|---|---|---|---|---|
| Dev | mlp | 0.5 | 1.39 | 1.31 | 1 | 1 |
| Dev | mlp | 2 | 1.75 | 1.64 | 1 | 1 |
| Dev | mlp | 8 | 2 | 1.86 | 1 | 1 |
| Dev | mlp | 32 | 2.09 | 1.94 | 1 | 1 |
| Dev | layernorm | 0.5 | 0.99 | 1.15 | 1.08 | 1 |
| Dev | layernorm | 2 | 1.29 | 1.13 | 1 | 1 |
| Dev | layernorm | 8 | 1.6 | 1.19 | 1 | 1 |
| Dev | layernorm | 32 | 1.73 | 1.21 | 1 | 1 |
| Dev | softmax | 0.5 | 1.12 | 1 | 1.15 | 1 |
| Dev | softmax | 2 | 1.2 | 1.01 | 1 | 1 |
| Dev | softmax | 8 | 1.35 | 1.1 | 1 | 1 |
| Dev | softmax | 32 | 1.41 | 1.13 | 1 | 1 |
| Held-out | attention | 0.5 | 1.16 | 1.26 | 1.54 | 1 |
| Held-out | attention | 2 | 1.39 | 1.49 | 1.44 | 1.01 |
| Held-out | attention | 8 | 1.55 | 1.65 | 1.37 | 1.01 |
| Held-out | attention | 32 | 1.61 | 1.71 | 1.35 | 1.01 |
| Held-out | adam | 0.5 | 1.73 | 1 | 1 | 1 |
| Held-out | adam | 2 | 2.21 | 1 | 1 | 1 |
| Held-out | adam | 8 | 2.59 | 1 | 1 | 1 |
| Held-out | adam | 32 | 2.74 | 1 | 1 | 1 |
| Held-out | gated | 0.5 | 1.47 | 1.08 | 1.01 | 1 |
| Held-out | gated | 2 | 2.26 | 1.14 | 1 | 1 |
| Held-out | gated | 8 | 3.11 | 1.23 | 1 | 1 |
| Held-out | gated | 32 | 3.54 | 1.27 | 1 | 1 |

1.00 is the cheapest schedule found by trying every subset of the shared nodes (24 cases). Greedy equals it on 21 and is within 1% on the rest (attention). Full fusion is up to 1.54x the best (attention at 0.5). One value is below 1: layernorm under eager at 0.5, a schedule outside the searched space, because with cheap memory the arithmetic eager avoids repeating wins. The cost model's constants were chosen before the held-out workloads were looked at and were not tuned; the dev workloads are where the policies were designed, so the held-out rows are the fairer test.

### 6. Shared nodes the best schedule stores

| Workload | Shared nodes | Price 0.5 | Price 2 | Price 8 | Price 32 |
|---|---|---|---|---|---|
| mlp | 1 | 0 of 1 | 0 of 1 | 0 of 1 | 0 of 1 |
| layernorm | 1 | 1 of 1 | 0 of 1 | 0 of 1 | 0 of 1 |
| softmax | 1 | 1 of 1 | 0 of 1 | 0 of 1 | 0 of 1 |
| attention | 2 | 1 of 2 | 1 of 2 | 1 of 2 | 1 of 2 |
| adam | 0 | - | - | - | - |
| gated | 2 | 1 of 2 | 0 of 2 | 0 of 2 | 0 of 2 |

A shared node feeds more than one kernel. Storing it saves arithmetic and costs memory traffic. The best schedule stores fewer as memory gets dearer, or the same number.

## How it was checked

- The interpreter counts what it executes. Static counts read from the kernels equal them for all 24 workload and policy pairs.
- Every kernel output matches the float64 reference to under 1e-6 relative, and a separate test pins the scalar functions.
- Mutation checks run by hand: breaking a stride, dropping the CSE, swapping a binary operand, dropping the permute in matmul, and changing the cost formula each make the tests fail. One mutation survives, a redundant guard in view lowering that cannot change a result.
- A hand-built graph with a known break-even (five chained exps shared by two outputs) checks that greedy and the exhaustive search flip from storing to inlining between price 1 and price 4.
- CI runs the tests on Node 20, 22 and 24, the browser test, gitleaks on full history and two semgrep rules (no innerHTML, no eval, no network calls).

## Limits

Six workloads at small sizes, one reduce axis, a model and not a device, and no timing. The exhaustive search covers shared nodes only. Counts depend on this lowering, which re-reads a stored node from memory in every kernel and does no loop-invariant hoisting, so they are not tinygrad's counts.

## License

MIT. Inspired by tinygrad (MIT, Copyright (c) 2024, the tiny corp). Weld uses none of its code.
