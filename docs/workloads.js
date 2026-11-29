// Six workloads written with the Graph API. Dev ones shaped the schedulers; held-out ones were defined with them but never used to change them.
import { Graph } from "./graph.js";
import { rng } from "./rng.js";

function gauss(seed, n, sd = 1) { const r = rng(seed), a = new Float32Array(n); for (let i = 0; i < n; i += 2) { const u = Math.max(r(), 1e-12), v = r(), m = Math.sqrt(-2 * Math.log(u)) * sd; a[i] = m * Math.cos(2 * Math.PI * v); if (i + 1 < n) a[i + 1] = m * Math.sin(2 * Math.PI * v); } return a; }
const uni = (seed, n, lo, hi) => { const r = rng(seed), a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = lo + (hi - lo) * r(); return a; };

const gelu = (g, x) => { const x3 = g.mul(g.mul(x, x), x), t = g.tanh(g.mul(g.add(x, g.mul(x3, 0.044715)), 0.7978845608028654)); return g.mul(g.mul(x, 0.5), g.add(t, 1)); };
const softmax = (g, x) => { const e = g.exp(g.sub(x, g.rmax(x))); return g.div(e, g.sum(e)); };
const sigmoid = (g, x) => g.recip(g.add(g.exp(g.neg(x)), 1));

export const WORKLOADS = {
  mlp: { set: "dev", about: "gelu(x @ W + b), x 32x64, W 64x128", build() { const g = new Graph(), x = g.leaf("x", [32, 64], gauss(1, 2048)), W = g.leaf("W", [64, 128], gauss(2, 8192, 0.125)), b = g.leaf("b", [1, 128], gauss(3, 128, 0.1)); return { g, outs: [gelu(g, g.add(g.matmul(x, W), b))] }; } },
  layernorm: { set: "dev", about: "layer norm over 256 features, 64 rows", build() { const g = new Graph(), x = g.leaf("x", [64, 256], gauss(4, 16384, 2)), ga = g.leaf("gamma", [1, 256], uni(5, 256, 0.5, 1.5)), be = g.leaf("beta", [1, 256], gauss(6, 256, 0.1)); const c = g.sub(x, g.mean(x)), v = g.mean(g.mul(c, c)); return { g, outs: [g.add(g.mul(g.mul(c, g.rsqrt(g.add(v, 1e-5))), ga), be)] }; } },
  softmax: { set: "dev", about: "softmax over 256 values, 64 rows", build() { const g = new Graph(), x = g.leaf("x", [64, 256], gauss(7, 16384, 3)); return { g, outs: [softmax(g, x)] }; } },
  attention: { set: "held-out", about: "softmax(q k^T / 4 + mask) v, 32 tokens, 16 dims", build() { const g = new Graph(), q = g.leaf("q", [32, 16], gauss(11, 512)), k = g.leaf("k", [32, 16], gauss(12, 512)), v = g.leaf("v", [32, 16], gauss(13, 512)); const mk = new Float32Array(1024); for (let i = 0; i < 32; i++) for (let j = 0; j < 32; j++) mk[i * 32 + j] = j > i ? -1e9 : 0; const mask = g.leaf("mask", [32, 32], mk); const s = g.add(g.mul(g.matmul(q, g.permute(k, [1, 0])), 0.25), mask); return { g, outs: [g.matmul(softmax(g, s), v)] }; } },
  adam: { set: "held-out", about: "one Adam step on 4096 parameters (three outputs, no reduce)", build() { const g = new Graph(), p = g.leaf("p", [1, 4096], gauss(21, 4096)), gr = g.leaf("g", [1, 4096], gauss(22, 4096, 0.1)), m = g.leaf("m", [1, 4096], gauss(23, 4096, 0.05)), v = g.leaf("v", [1, 4096], uni(24, 4096, 0, 0.01)); const m2 = g.add(g.mul(m, 0.9), g.mul(gr, 0.1)), v2 = g.add(g.mul(v, 0.999), g.mul(g.mul(gr, gr), 0.001)); const p2 = g.sub(p, g.mul(g.div(m2, g.add(g.sqrt(v2), 1e-8)), 0.001)); return { g, outs: [p2, m2, v2] }; } },
  gated: { set: "held-out", about: "h = x + y; rms norm; silu(norm * w) * h, 64 rows of 128", build() { const g = new Graph(), x = g.leaf("x", [64, 128], gauss(31, 8192)), y = g.leaf("y", [64, 128], gauss(32, 8192, 0.5)), w = g.leaf("w", [1, 128], uni(33, 128, 0.5, 1.5)); const h = g.add(x, y), r = g.rsqrt(g.add(g.mean(g.mul(h, h)), 1e-6)), n = g.mul(g.mul(h, r), w); return { g, outs: [g.mul(g.mul(n, sigmoid(g, n)), h)] }; } },
};
export const NAMES = Object.keys(WORKLOADS), DEV = NAMES.filter((n) => WORKLOADS[n].set === "dev"), HELD = NAMES.filter((n) => WORKLOADS[n].set === "held-out");
