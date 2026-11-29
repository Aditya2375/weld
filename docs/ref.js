// Reference evaluator: walks the graph node by node, in float64, storing every intermediate in full.
// It shares only the scalar functions with the kernels. Its traversal is separate code, so it can catch a lowering bug.
import { FN } from "./graph.js";

const size = (s) => s.reduce((a, b) => a * b, 1);
export function reference(outs) {
  const memo = new Map();
  const ev = (n) => {
    if (memo.has(n.id)) return memo.get(n.id);
    let a;
    if (n.kind === "leaf") a = Float64Array.from(n.data);
    else if (n.kind === "const") a = Float64Array.of(n.value);
    else if (n.kind === "un") a = ev(n.src[0]).map(FN[n.op]);
    else if (n.kind === "bin") { const x = ev(n.src[0]), y = ev(n.src[1]); a = x.map((v, i) => FN[n.op](v, y[i])); }
    else if (n.kind === "red") {
      const x = ev(n.src[0]), K = n.src[0].shape[n.src[0].shape.length - 1], N = x.length / K;
      a = new Float64Array(N);
      for (let i = 0; i < N; i++) { let acc = n.op === "sum" ? 0 : -Infinity; for (let k = 0; k < K; k++) acc = n.op === "sum" ? acc + x[i * K + k] : FN.max(acc, x[i * K + k]); a[i] = acc; }
    } else if (n.kind === "view") {
      const s = n.src[0], x = ev(s), N = size(n.shape), idx = new Array(n.shape.length).fill(0);
      const st = []; { let m = 1; for (let d = s.shape.length - 1; d >= 0; d--) { st[d] = m; m *= s.shape[d]; } }
      a = new Float64Array(N);
      for (let f = 0; f < N; f++) {
        let r = f; for (let d = n.shape.length - 1; d >= 0; d--) { idx[d] = r % n.shape[d]; r = Math.floor(r / n.shape[d]); }
        let off = 0; n.map.forEach((k, j) => { if (k !== null && s.shape[k] !== 1) off += idx[j] * st[k]; });
        a[f] = x[off];
      }
    } else throw new Error("unknown node kind " + n.kind);
    memo.set(n.id, a); return a;
  };
  return outs.map(ev);
}
