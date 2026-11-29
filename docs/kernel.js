// Lowering: turn one realized node into a kernel, a flat list of loads and arithmetic that an interpreter runs.
// Unrealized elementwise nodes are inlined into the kernels that use them. Identical (node, index) pairs inside one kernel are computed once.
import { FN } from "./graph.js";

const size = (s) => s.reduce((a, b) => a * b, 1);
export const isCompute = (n) => n.kind === "un" || n.kind === "bin" || n.kind === "red";
export const base = (n) => { while (n.kind === "view") n = n.src[0]; return n; };

export function reachable(outs) {
  const seen = new Map();
  const walk = (n) => { if (seen.has(n.id)) return; seen.set(n.id, n); n.src.forEach(walk); };
  outs.forEach(walk);
  return [...seen.values()].sort((a, b) => a.id - b.id);
}

export function buildKernel(n, realized) {
  const rank = n.shape.length, isRed = n.kind === "red";
  const body = isRed ? n.src[0] : n, K = isRed ? body.shape[rank - 1] : 1;
  const instrs = [], cse = new Map();
  const put = (key, ins) => { if (cse.has(key)) return cse.get(key); instrs.push(ins); cse.set(key, instrs.length - 1); return instrs.length - 1; };
  const emit = (node, idx, force) => {
    if (node.kind === "view") return emit(node.src[0], node.src[0].shape.map((len, k) => { const j = node.map.indexOf(k); return j < 0 || len === 1 ? null : idx[j]; }), false);
    if (node.kind === "const") return put(`${node.id}`, { op: "const", v: node.value });
    const isBuf = node.kind === "leaf" || (realized.has(node.id) && !force);
    if (isBuf) {
      const terms = []; let stride = 1;
      for (let d = node.shape.length - 1; d >= 0; d--) { if (idx[d] !== null && node.shape[d] !== 1) terms.push([idx[d], stride]); stride *= node.shape[d]; }
      return put(`L${node.id}|${terms.map((t) => t.join("*")).join("+")}`, { op: "load", ref: node, terms });
    }
    if (node.kind === "red") throw new Error(`reduce node ${node.id} is not realized`);
    const a = emit(node.src[0], idx, false);
    if (node.kind === "un") return put(`${node.id}|${idx.join(",")}`, { op: "un", f: node.op, a });
    return put(`${node.id}|${idx.join(",")}`, { op: "bin", f: node.op, a, b: emit(node.src[1], idx, false) });
  };
  const result = emit(body, body.shape.map((len, d) => (len === 1 ? null : d)), !isRed);
  return { node: n, id: n.id, shape: n.shape, rank, K, red: isRed ? n.op : null, instrs, result };
}

export function lower(outs, realized) {
  return reachable(outs).filter((n) => isCompute(n) && realized.has(n.id)).map((n) => buildKernel(n, realized));
}

// static counts: exact, because the loops have fixed trip counts and the body has no branches
export function kernelStats(k) {
  const N = size(k.shape), trips = N * k.K;
  const unbin = k.instrs.filter((i) => i.op === "un" || i.op === "bin").length, loads = k.instrs.filter((i) => i.op === "load");
  const bufs = new Set(loads.map((i) => i.ref.id));
  return { ops: trips * (unbin + (k.red ? 1 : 0)), loads: trips * loads.length, stores: N, bytes: 4 * ([...new Set(loads.map((i) => i.ref))].reduce((s, r) => s + size(r.shape), 0) + N), reads: bufs.size };
}
export function metrics(kernels, outs) {
  const m = { kernels: kernels.length, ops: 0, loads: 0, stores: 0, bytes: 0, interBuffers: 0, interBytes: 0 };
  const outIds = new Set(outs.map((o) => base(o).id));
  for (const k of kernels) {
    const s = kernelStats(k); m.ops += s.ops; m.loads += s.loads; m.stores += s.stores; m.bytes += s.bytes;
    if (!outIds.has(k.id)) { m.interBuffers++; m.interBytes += 4 * size(k.shape); }
  }
  return m;
}

// interpreter; counts what it actually executes
export function execute(kernels, outs) {
  const bufs = new Map(), count = { ops: 0, loads: 0, stores: 0 };
  const dataOf = (n) => (n.kind === "leaf" ? n.data : bufs.get(n.id));
  for (const k of kernels) {
    const N = size(k.shape), out = new Float32Array(N), t = new Float64Array(k.instrs.length), iv = new Int32Array(k.rank);
    const steps = k.instrs.map((ins, p) => {
      if (ins.op === "const") return () => { t[p] = ins.v; };
      if (ins.op === "load") { const data = dataOf(ins.ref), tv = ins.terms.map((x) => x[0]), ts = ins.terms.map((x) => x[1]); return () => { let o = 0; for (let q = 0; q < tv.length; q++) o += iv[tv[q]] * ts[q]; t[p] = data[o]; count.loads++; }; }
      if (ins.op === "un") { const f = FN[ins.f]; return () => { t[p] = f(t[ins.a]); count.ops++; }; }
      const f = FN[ins.f]; return () => { t[p] = f(t[ins.a], t[ins.b]); count.ops++; };
    });
    const body = () => { for (let q = 0; q < steps.length; q++) steps[q](); };
    for (let f = 0; f < N; f++) {
      let r = f; for (let d = k.rank - 1; d >= 0; d--) { iv[d] = r % k.shape[d]; r = Math.floor(r / k.shape[d]); }
      if (k.red) {
        const fn = k.red === "sum" ? FN.add : FN.max; let acc = k.red === "sum" ? 0 : -Infinity;
        for (let j = 0; j < k.K; j++) { iv[k.rank - 1] = j; body(); acc = fn(acc, t[k.result]); count.ops++; }
        out[f] = acc;
      } else { body(); out[f] = t[k.result]; }
      count.stores++;
    }
    bufs.set(k.id, out);
  }
  return { outs: outs.map((o) => { const b = base(o); if (size(o.shape) !== size(b.shape)) throw new Error("output view changes size"); return dataOf(b); }), count };
}

// readable form of a kernel
const SYM = { add: "+", sub: "-", mul: "*", div: "/" };
export function printKernel(k, name = (n) => `b${n.id}`) {
  const outer = []; // output axes that loop (size-1 axes do not)
  k.shape.forEach((n, d) => { if (!(k.red && d === k.rank - 1) && n !== 1) outer.push(d); });
  const outIdx = k.shape.map((n, d) => (n === 1 || (k.red && d === k.rank - 1) ? "0" : `i${d}`)).join(", ");
  const ref = (ins) => `${name(ins.ref)}[${ins.terms.length ? ins.terms.map(([v, s]) => `${k.red && v === k.rank - 1 ? "k" : "i" + v}${s === 1 ? "" : "*" + s}`).join(" + ") : "0"}]`;
  const body = k.instrs.map((ins, p) => `t${p} = ${ins.op === "const" ? String(ins.v) : ins.op === "load" ? ref(ins) : ins.op === "un" ? `${ins.f}(t${ins.a})` : SYM[ins.f] ? `t${ins.a} ${SYM[ins.f]} t${ins.b}` : `${ins.f}(t${ins.a}, t${ins.b})`}`);
  const lines = [`kernel ${name(k.node)}  shape [${k.shape}]${k.red ? `  ${k.red} over k < ${k.K}` : ""}`];
  const w = (s, d) => lines.push("  ".repeat(d) + s);
  let d = 1; for (const ax of outer) { w(`for i${ax} in 0..${k.shape[ax]}`, d); d++; }
  if (k.red) { w(`acc = ${k.red === "sum" ? "0" : "-inf"}`, d); w(`for k in 0..${k.K}`, d); body.forEach((l) => w(l, d + 1)); w(k.red === "sum" ? `acc = acc + t${k.result}` : `acc = max(acc, t${k.result})`, d + 1); w(`${name(k.node)}[${outIdx}] = acc`, d); }
  else { body.forEach((l) => w(l, d)); w(`${name(k.node)}[${outIdx}] = t${k.result}`, d); }
  return lines.join("\n");
}
