// unit tests: graph rules, views, matmul, lowering, interpreter, schedulers, cost model.
import { Graph, FN } from "../docs/graph.js";
import { reference } from "../docs/ref.js";
import { lower, metrics, execute, printKernel, reachable, kernelStats } from "../docs/kernel.js";
import { realizedFor, plan, candidates, greedy, optimal, costOf, measure, consumerCounts } from "../docs/plan.js";
import * as E from "../docs/eval.js";

let failed = 0;
function ok(c, name) { if (!c) { failed++; console.error("FAIL " + name); } }
const eq = (a, b, name) => ok(JSON.stringify(a) === JSON.stringify(b), `${name}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);
const throws = (f, name) => { let t = false; try { f(); } catch { t = true; } ok(t, name); };
const F = (a) => Float32Array.from(a);

// scalar meaning of every op (the reference and the kernels both use FN, so pin it here)
eq([FN.neg(2), FN.exp(0), FN.tanh(0), FN.sqrt(9), FN.rsqrt(4), FN.recip(4)], [-2, 1, 0, 3, 0.5, 0.25], "unary op values");
eq([FN.add(5, 3), FN.sub(5, 3), FN.mul(5, 3), FN.div(6, 3), FN.max(2, 7), FN.max(7, 2)], [8, 2, 15, 2, 7, 7], "binary op values");
eq([FN.exp(1) === Math.E, Math.abs(FN.tanh(1) - 0.7615941559557649) < 1e-15], [true, true], "exp and tanh");
// the cost formula
eq(costOf({ ops: 1, loads: 2, stores: 3, kernels: 4 }, { r: 10, l: 100 }), 451, "cost = ops + r * (loads + stores) + l * kernels");

// graph rules
{
  const g = new Graph(), a = g.leaf("a", [2, 3], F([1, 2, 3, 4, 5, 6])), b = g.leaf("b", [1, 3], F([10, 20, 30]));
  eq(g.add(a, b).shape, [2, 3], "broadcast a size-1 axis"); eq(g.mul(a, 2).shape, [2, 3], "a number becomes a broadcast constant");
  throws(() => g.add(a, g.leaf("c", [2, 2], F([1, 2, 3, 4]))), "mismatched shapes are rejected");
  throws(() => g.add(a, g.leaf("d", [3], F([1, 2, 3]))), "rank mismatch is rejected");
  throws(() => g.leaf("e", [2, 2], F([1, 2, 3])), "leaf data length is checked");
  throws(() => g.view(a, [3], [1]), "a view may not drop an axis of size > 1");
  throws(() => g.un("sin", a), "unknown unary op"); throws(() => g.bin("pow", a, a), "unknown binary op"); throws(() => g.red("min", a), "unknown reduce op");
  eq(g.permute(a, [1, 0]).shape, [3, 2], "permute shape"); eq(g.unsqueeze(a, 1).shape, [2, 1, 3], "unsqueeze shape"); eq(g.red("sum", a).shape, [2, 1], "reduce keeps the last axis at size 1");
  eq(Array.from(reference([g.permute(a, [1, 0])])[0]), [1, 4, 2, 5, 3, 6], "permute reads transposed");
  eq(Array.from(reference([g.add(a, b)])[0]), [11, 22, 33, 14, 25, 36], "broadcast add");
  eq(Array.from(reference([g.sum(a)])[0]), [6, 15], "row sums"); eq(Array.from(reference([g.rmax(g.neg(a))])[0]), [-1, -4], "row max of negatives");
  eq(Array.from(reference([g.expand(g.unsqueeze(g.sum(a), 0), [2, 2, 1])])[0]), [6, 15, 6, 15], "unsqueeze then expand");
}

// matmul against a plain triple loop, with small integers so every policy is exact
for (const [M, K, N] of [[1, 1, 1], [3, 4, 5], [7, 2, 3], [4, 1, 6]]) {
  const g = new Graph(), A = Array.from({ length: M * K }, (_, i) => (i * 7) % 5 - 2), B = Array.from({ length: K * N }, (_, i) => (i * 3) % 7 - 3);
  const out = g.matmul(g.leaf("A", [M, K], F(A)), g.leaf("B", [K, N], F(B)));
  const want = []; for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; for (let k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j]; want.push(s); }
  eq(out.shape, [M, N], `matmul ${M}x${K}x${N} shape`); eq(Array.from(reference([out])[0]), want, `matmul ${M}x${K}x${N} reference`);
  for (const p of ["eager", "elementwise", "full", "greedy"]) eq(Array.from(execute(lower([out], plan([out], p)), [out]).outs[0]), want, `matmul ${M}x${K}x${N} kernels, ${p}`);
}

// policies on a tiny graph with known answers: sum(exp(x - max(x))) / ... (softmax of one row)
{
  const g = new Graph(), x = g.leaf("x", [2, 4], F([0, 1, 2, 3, 3, 2, 1, 0])), m = g.rmax(x), d = g.sub(x, m), e = g.exp(d), s = g.sum(e), o = g.div(e, s);
  const cnt = (p) => realizedFor([o], p).size;
  eq([cnt("eager"), cnt("elementwise"), cnt("full")], [5, 4, 3], "softmax: buffers per policy (eager, elementwise, full)");
  eq([...realizedFor([o], "full")].sort((a, b) => a - b), [m.id, s.id, o.id], "full: the two reduces and the output");
  eq([...realizedFor([o], "elementwise")].sort((a, b) => a - b), [m.id, e.id, s.id, o.id].sort((a, b) => a - b), "elementwise: the sum's input (exp) is stored, the max reads the leaf directly");
  eq(candidates([o]).map((c) => c.id), [e.id], "exp(x - max) is the one shared elementwise node");
  eq(consumerCounts([o]).get(e.id), 2, "exp(x - max) has two consumers");
  const k = lower([o], realizedFor([o], "full"));
  eq(k.map((q) => [q.red, q.K, q.instrs.length]), [["max", 4, 1], ["sum", 4, 4], [null, 1, 6]], "softmax full: kernel kinds and instruction counts");
  const r = execute(k, [o]).outs[0], ref = reference([o])[0];
  ok(r.every((v, i) => Math.abs(v - ref[i]) < 1e-6), "softmax kernels match the reference");
  ok(Math.abs(r[0] + r[1] + r[2] + r[3] - 1) < 1e-6, "softmax rows sum to 1");
  throws(() => lower([o], new Set([o.id])), "a reduce that is not realized cannot be lowered");
}

// CSE: the same node at the same index is computed once, and x * x loads x once
{
  const g = new Graph(), x = g.leaf("x", [4, 4], F(Array.from({ length: 16 }, (_, i) => i))), o = g.mul(x, x);
  const k = lower([o], realizedFor([o], "full"))[0];
  eq(k.instrs.map((i) => i.op), ["load", "bin"], "x * x: one load, one multiply");
  eq(kernelStats(k), { ops: 16, loads: 16, stores: 16, bytes: 128, reads: 1 }, "x * x: static counts");
}

// the interpreter counts what it executes, and the static counts match, for every workload and policy
for (const n of E.NAMES) for (const p of E.POLICIES) {
  const r = E.run(n, p), m = r.m;
  ok(r.count.ops === m.ops && r.count.loads === m.loads && r.count.stores === m.stores, `${n}/${p}: static counts equal executed counts`);
  ok(r.err < 1e-6, `${n}/${p}: matches the float64 reference (${r.err})`);
  ok(Number.isFinite(r.cost) && r.cost > 0, `${n}/${p}: cost is finite`);
}
for (const n of E.NAMES) {
  const { outs } = E.WORKLOADS[n].build(), c = reachable(outs).filter((q) => q.kind === "un" || q.kind === "bin" || q.kind === "red").length;
  eq(E.run(n, "eager").m.kernels, c, `${n}: eager makes one kernel per compute node`);
  const k = ["eager", "elementwise", "full"].map((p) => E.run(n, p).m.kernels); ok(k[0] >= k[1] && k[1] >= k[2], `${n}: kernel counts fall from eager to full`);
  ok(E.run(n, "full").m.bytes <= E.run(n, "eager").m.bytes, `${n}: full fusion moves no more bytes than eager`);
}

// cost model on a graph built to have a known break-even: five chained exps shared by two outputs
{
  const g = new Graph(), x = g.leaf("x", [1, 1000], F(Array.from({ length: 1000 }, (_, i) => (i % 7) / 10)));
  let s = x; for (let i = 0; i < 5; i++) s = g.exp(s);
  const outs = [g.add(s, 1), g.mul(s, 2)], N = 1000;
  eq(candidates(outs).map((c) => c.id), [s.id], "the shared chain end is the only candidate");
  const cost = (R, p) => costOf(measure(outs, R), p), full = realizedFor(outs, "full"), stored = new Set(full).add(s.id);
  eq([measure(outs, full).ops, measure(outs, stored).ops], [12 * N, 7 * N], "inlining recomputes five exps in each of two kernels (12N ops against 7N)");
  const lo = { r: 1, l: 0 }, hi = { r: 4, l: 0 };
  ok(cost(stored, lo) < cost(full, lo) && cost(full, hi) < cost(stored, hi), "break-even between r=1 and r=4 when launches are free");
  eq([greedy(outs, lo).has(s.id), greedy(outs, hi).has(s.id)], [true, false], "greedy stores the chain at r=1 and inlines it at r=4");
  eq([optimal(outs, lo).has(s.id), optimal(outs, hi).has(s.id)], [true, false], "optimal agrees");
  ok(cost(stored, { r: 1, l: 5000 }) > cost(full, { r: 1, l: 5000 }), "a large launch cost flips the decision back to inlining");
}
// the modeled cost follows the price asked for, whatever was asked before
E.run("softmax", "full", { ...E.DEFAULT_COST, r: 2 });
ok(E.run("softmax", "full", { ...E.DEFAULT_COST, r: 32 }).cost > E.run("softmax", "full", { ...E.DEFAULT_COST, r: 2 }).cost, "run() cost uses the price passed in, not a cached one");
// optimal is never worse than greedy or full on any workload and memory price
for (const n of E.NAMES) for (const r of E.R_CHOICES) {
  const p = { ...E.DEFAULT_COST, r }, { outs } = E.WORKLOADS[n].build(), o = costOf(measure(outs, optimal(outs, p)), p);
  ok(o <= costOf(measure(outs, greedy(outs, p)), p) && o <= costOf(measure(outs, realizedFor(outs, "full")), p), `${n} r=${r}: optimal <= greedy and full`);
}
// why fusion changes the bits: round every op to float32 and all three policies give the same bits again
{
  const orig = { ...FN };
  try {
    for (const k of Object.keys(FN)) FN[k] = (...a) => Math.fround(orig[k](...a));
    for (const n of E.NAMES) {
      const { outs } = E.WORKLOADS[n].build(), res = ["eager", "elementwise", "full"].map((p) => execute(lower(outs, realizedFor(outs, p)), outs).outs);
      ok(res.every((r) => r.every((o, i) => o.every((v, j) => v === res[0][i][j]))), `${n}: with float32 rounding after every op, eager, elementwise and full agree bit for bit`);
    }
  } finally { Object.assign(FN, orig); }
}
// the printed kernel is the executed kernel
{
  const { outs } = E.WORKLOADS.softmax.build(), text = E.kernelText("softmax", "full");
  ok(text.includes("acc = max(acc, t0)") && text.includes("t5 = t3 / t4") && text.split("kernel b").length === 4, "softmax text: three kernels with the expected statements");
  ok(printKernel(lower(outs, realizedFor(outs, "full"))[0], () => "buf").includes("buf[i0, 0] = acc"), "printKernel uses the name function");
}
console.log(failed ? `unit: ${failed} FAILURES` : "unit: all pass");
process.exit(failed ? 1 : 0);
