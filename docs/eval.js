// Every number in the README and the Results tab comes from here.
import { WORKLOADS, NAMES, DEV, HELD } from "./workloads.js";
import { POLICIES, DEFAULT_COST, plan, costOf, measure, optimal, candidates } from "./plan.js";
import { lower, metrics, execute, printKernel, reachable, base, isCompute } from "./kernel.js";
import { reference } from "./ref.js";

export { NAMES, DEV, HELD, POLICIES, WORKLOADS, DEFAULT_COST };
export const R_CHOICES = [0.5, 2, 8, 32];
const r1 = (x) => Math.round(x * 10) / 10, r2 = (x) => Math.round(x * 100) / 100;
const kb = (b) => r1(b / 1024), k1 = (x) => r1(x / 1000);
const cache = new Map();
const memo = (k, f) => { if (!cache.has(k)) cache.set(k, f()); return cache.get(k); };
const built = (name) => memo("b" + name, () => WORKLOADS[name].build());
const refOf = (name) => memo("r" + name, () => reference(built(name).outs));

export function run(name, policy, p = DEFAULT_COST) { const x = runCore(name, policy, p); return { ...x, cost: costOf(x.m, p) }; }
function runCore(name, policy, p) {
  return memo(`run${name}${policy}${policy === "greedy" ? p.r + "," + p.l : ""}`, () => {
    const { outs } = built(name), R = plan(outs, policy, p), kernels = lower(outs, R), m = metrics(kernels, outs), ex = execute(kernels, outs), ref = refOf(name);
    let e = 0, s = 0; ex.outs.forEach((o, i) => o.forEach((v, j) => { e = Math.max(e, Math.abs(v - ref[i][j])); s = Math.max(s, Math.abs(ref[i][j])); }));
    return { R, kernels, m, count: ex.count, outs: ex.outs, err: e / s };
  });
}
export function nodeName(name) { const { g } = built(name); return (n) => (n.kind === "leaf" ? n.name : `b${n.id}`); }
export function graphLines(name, policy, p) {
  const { outs } = built(name), r = run(name, policy, p), nm = nodeName(name);
  return reachable(outs).filter((n) => n.kind !== "const" && n.kind !== "view").map((n) => {
    const what = n.kind === "leaf" ? `input ${n.name}` : n.kind === "view" ? "view" : n.kind === "red" ? `${n.op} over last axis` : n.op;
    const tag = n.kind === "leaf" ? "buffer" : n.kind === "view" ? "" : r.R.has(n.id) ? "BUFFER" : "inlined";
    return `${(n.kind === "leaf" ? n.name : "b" + n.id).padEnd(7)} [${n.shape}]`.padEnd(24) + ` ${what.padEnd(22)} ${tag}`;
  });
}
export const kernelText = (name, policy, p) => run(name, policy, p).kernels.map((k) => printKernel(k, nodeName(name))).join("\n\n");

// 1
export function scheduleTable() {
  const rows = [];
  for (const n of NAMES) for (const p of POLICIES) { const m = run(n, p).m; rows.push([WORKLOADS[n].set === "dev" ? "Dev" : "Held-out", n, p, m.kernels, m.interBuffers, kb(m.interBytes), kb(m.bytes), k1(m.ops), k1(m.loads)]); }
  return rows;
}
// 2
export function savingsTable() {
  return NAMES.map((n) => { const e = run(n, "eager").m, f = run(n, "full").m, w = run(n, "elementwise").m; return [n, `${e.kernels} -> ${w.kernels} -> ${f.kernels}`, r2(f.bytes / e.bytes), r2(f.loads / e.loads), r2(w.ops / e.ops), r2(f.ops / e.ops)]; });
}
// 3: the product buffer of a matmul
export function matmulTable() {
  const rows = [];
  for (const n of NAMES) {
    const { outs } = built(n);
    for (const node of reachable(outs)) if (node.kind === "red" && node.src[0].shape.length === 3) {
      const prod = base(node.src[0]), [M, N, K] = prod.shape, eager = run(n, "eager"), full = run(n, "full");
      rows.push([n, `${M}x${K} @ ${K}x${N}`, kb(4 * M * N * K), eager.R.has(prod.id) ? "stored" : "inlined", full.R.has(prod.id) ? "stored" : "inlined", 2 * M * N * K]);
    }
  }
  return rows;
}
// 4
export function numericsTable() {
  return NAMES.map((n) => { const e = run(n, "eager"); const same = (p) => { const o = run(n, p); return o.outs.every((a, i) => a.every((v, j) => v === e.outs[i][j])) ? "identical" : "differs"; };
    const f = (x) => x.toExponential(1); return [n, f(e.err), f(run(n, "elementwise").err), same("elementwise"), f(run(n, "full").err), same("full")]; });
}
// 5: modeled cost relative to the best schedule among all subsets of shared nodes
export function costTable() {
  const rows = [];
  for (const n of NAMES) for (const r of R_CHOICES) {
    const p = { ...DEFAULT_COST, r }, { outs } = built(n), best = costOf(measure(outs, optimal(outs, p)), p);
    const rel = (pol) => r2(costOf(measure(outs, plan(outs, pol, p)), p) / best);
    rows.push([WORKLOADS[n].set === "dev" ? "Dev" : "Held-out", n, r, rel("eager"), rel("elementwise"), rel("full"), rel("greedy")]);
  }
  return rows;
}
// 6: how many shared nodes the optimum stores, by memory price
export function sharedTable() {
  const rows = [];
  for (const n of NAMES) {
    const { outs } = built(n), cand = candidates(outs); if (!cand.length) { rows.push([n, 0, "-", "-", "-", "-"]); continue; }
    rows.push([n, cand.length, ...R_CHOICES.map((r) => { const R = optimal(outs, { ...DEFAULT_COST, r }); return `${cand.filter((c) => R.has(c.id)).length} of ${cand.length}`; })]);
  }
  return rows;
}
export function summary() {
  const ct = costTable(), exact = ct.filter((r) => r[6] === 1).length;
  return { rows: ct.length, greedyOptimal: exact, greedyWorst: Math.max(...ct.map((r) => r[6])), fullWorst: Math.max(...ct.map((r) => r[5])) };
}
