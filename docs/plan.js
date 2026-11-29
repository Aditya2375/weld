// Schedulers: decide which nodes become buffers (realized). Every other elementwise node is inlined into its consumers.
import { isCompute, base, reachable, lower, metrics } from "./kernel.js";

export const POLICIES = ["eager", "elementwise", "full", "greedy"];
export const DEFAULT_COST = { r: 8, l: 2000 };

export function consumerCounts(outs) {
  const c = new Map();
  for (const n of reachable(outs)) if (isCompute(n)) for (const s of n.src) { const b = base(s); c.set(b.id, (c.get(b.id) || 0) + 1); }
  for (const o of outs) { const b = base(o); c.set(b.id, (c.get(b.id) || 0) + 1); }
  return c;
}
const outIds = (outs) => outs.map((o) => base(o).id);

// eager: every op is its own kernel, as if each line of a program ran at once.
// elementwise: chains of elementwise ops fuse, but a reduce reads a stored input.
// full: elementwise ops are also inlined into the reduce that consumes them (what tinygrad's scheduler does for a reduce's input).
export function realizedFor(outs, policy) {
  const nodes = reachable(outs).filter(isCompute), R = new Set(outIds(outs));
  if (policy === "eager") nodes.forEach((n) => R.add(n.id));
  else for (const n of nodes) if (n.kind === "red") { R.add(n.id); if (policy === "elementwise") { const b = base(n.src[0]); if (isCompute(b)) R.add(b.id); } }
  return R;
}
export const costOf = (m, p = DEFAULT_COST) => m.ops + p.r * (m.loads + m.stores) + p.l * m.kernels;
export const measure = (outs, R) => metrics(lower(outs, R), outs);

// nodes that full fusion would recompute in more than one place
export function candidates(outs) {
  const R = realizedFor(outs, "full"), cc = consumerCounts(outs);
  return reachable(outs).filter((n) => (n.kind === "un" || n.kind === "bin") && !R.has(n.id) && (cc.get(n.id) || 0) >= 2);
}
// greedy: start from full fusion, then realize a shared node whenever that lowers the modeled cost
export function greedy(outs, p = DEFAULT_COST) {
  let R = realizedFor(outs, "full"), best = costOf(measure(outs, R), p);
  for (const c of candidates(outs)) { const R2 = new Set(R).add(c.id), v = costOf(measure(outs, R2), p); if (v < best) { R = R2; best = v; } }
  return R;
}
// optimal over every subset of the shared nodes (exponential, so capped)
export function optimal(outs, p = DEFAULT_COST) {
  const cand = candidates(outs); if (cand.length > 14) throw new Error("too many candidates");
  const full = realizedFor(outs, "full"); let bestR = full, best = Infinity;
  for (let mask = 0; mask < 1 << cand.length; mask++) {
    const R = new Set(full); cand.forEach((c, i) => { if (mask >> i & 1) R.add(c.id); });
    const v = costOf(measure(outs, R), p); if (v < best) { best = v; bestR = R; }
  }
  return bestR;
}
export function plan(outs, policy, p = DEFAULT_COST) { return policy === "greedy" ? greedy(outs, p) : realizedFor(outs, policy); }
