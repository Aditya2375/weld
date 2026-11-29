// A lazy tensor graph. Nothing is computed when you build it: each call adds a node.
// Node kinds: leaf (data), const (scalar literal), un (unary op), bin (binary op),
// red (sum or max over the last axis, keeping that axis with size 1), view (permute, add or drop size-1 axes, broadcast size-1 axes).
export const UN = ["neg", "exp", "tanh", "sqrt", "rsqrt", "recip"];
export const BIN = ["add", "sub", "mul", "div", "max"];
export const RED = ["sum", "max"];

export class Graph {
  constructor() { this.nodes = []; }
  push(n) { n.id = this.nodes.length; this.nodes.push(n); return n; }
  leaf(name, shape, data) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (data.length !== size) throw new Error(`leaf ${name}: ${data.length} values for shape [${shape}]`);
    return this.push({ kind: "leaf", name, shape: [...shape], src: [], data });
  }
  cst(value, rank) { return this.push({ kind: "const", value, shape: Array(rank).fill(1), src: [] }); }
  un(op, x) { if (!UN.includes(op)) throw new Error("unknown unary op " + op); return this.push({ kind: "un", op, shape: [...x.shape], src: [x] }); }
  bin(op, a, b) {
    if (!BIN.includes(op)) throw new Error("unknown binary op " + op);
    if (typeof b === "number") b = this.cst(b, a.shape.length);
    if (typeof a === "number") a = this.cst(a, b.shape.length);
    if (a.shape.length !== b.shape.length) throw new Error(`rank mismatch [${a.shape}] vs [${b.shape}]`);
    const shape = a.shape.map((n, i) => {
      const m = b.shape[i];
      if (n !== m && n !== 1 && m !== 1) throw new Error(`cannot broadcast [${a.shape}] with [${b.shape}]`);
      return Math.max(n, m);
    });
    return this.push({ kind: "bin", op, shape, src: [this.expand(a, shape), this.expand(b, shape)] });
  }
  red(op, x) {
    if (!RED.includes(op)) throw new Error("unknown reduce op " + op);
    const shape = [...x.shape.slice(0, -1), 1];
    return this.push({ kind: "red", op, shape, src: [x] });
  }
  // map[j] = the source axis that output axis j reads, or null for a new axis. Source axes that no output axis reads must have size 1.
  view(x, shape, map) {
    const used = new Set(map.filter((m) => m !== null));
    x.shape.forEach((n, k) => { if (!used.has(k) && n !== 1) throw new Error(`view drops axis ${k} of size ${n}`); });
    map.forEach((k, j) => { if (k !== null && x.shape[k] !== 1 && x.shape[k] !== shape[j]) throw new Error(`view axis ${j}: source ${x.shape[k]} vs ${shape[j]}`); });
    return this.push({ kind: "view", shape: [...shape], map: [...map], src: [x] });
  }
  expand(x, shape) {
    if (x.shape.every((n, i) => n === shape[i])) return x;
    return this.view(x, shape, x.shape.map((_, i) => i));
  }
  permute(x, perm) { return this.view(x, perm.map((p) => x.shape[p]), perm); }
  unsqueeze(x, axis) { const map = x.shape.map((_, i) => i); map.splice(axis, 0, null); const shape = [...x.shape]; shape.splice(axis, 0, 1); return this.view(x, shape, map); }
  squeezeLast(x) { return this.view(x, x.shape.slice(0, -1), x.shape.slice(0, -1).map((_, i) => i)); }

  // conveniences
  neg(x) { return this.un("neg", x); } exp(x) { return this.un("exp", x); } tanh(x) { return this.un("tanh", x); }
  sqrt(x) { return this.un("sqrt", x); } rsqrt(x) { return this.un("rsqrt", x); } recip(x) { return this.un("recip", x); }
  add(a, b) { return this.bin("add", a, b); }
  sub(a, b) { return this.bin("sub", a, b); }
  mul(a, b) { return this.bin("mul", a, b); }
  div(a, b) { return this.bin("div", a, b); }
  sum(x) { return this.red("sum", x); }
  rmax(x) { return this.red("max", x); }
  mean(x) { return this.mul(this.sum(x), 1 / x.shape[x.shape.length - 1]); }
  // [M,K] @ [K,N]: multiply [M,1,K] by [1,N,K], broadcast both to [M,N,K], sum the last axis. The product is never stored if it is fused.
  matmul(a, b) {
    const [M, K] = a.shape, [K2, N] = b.shape;
    if (K !== K2) throw new Error(`matmul [${a.shape}] @ [${b.shape}]`);
    const A = this.expand(this.unsqueeze(a, 1), [M, N, K]), B = this.expand(this.unsqueeze(this.permute(b, [1, 0]), 0), [M, N, K]);
    return this.squeezeLast(this.sum(this.mul(A, B)));
  }
}

// scalar meaning of every op, shared by the reference evaluator and the kernel interpreter
export const FN = {
  neg: (a) => -a, exp: Math.exp, tanh: Math.tanh, sqrt: Math.sqrt, rsqrt: (a) => 1 / Math.sqrt(a), recip: (a) => 1 / a,
  add: (a, b) => a + b, sub: (a, b) => a - b, mul: (a, b) => a * b, div: (a, b) => a / b, max: (a, b) => (a > b ? a : b),
};
