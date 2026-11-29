import * as E from "./eval.js";

const $ = (sel) => document.querySelector(sel);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "text") el.textContent = v; else el.setAttribute(k, v); }
  for (const kid of kids.flat(9)) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}
function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
function into(sel, ...kids) { const el = $(sel); clear(el); el.append(...kids.flat(9).filter((k) => k !== null && k !== undefined)); return el; }

// ---------- playground ----------
const S = { w: "softmax", p: "full", r: 8 };
const PICK = { w: E.NAMES, p: E.POLICIES, r: E.R_CHOICES };
const IDS = { w: "#w-select", p: "#p-select", r: "#r-select" };
const LABEL = {
  w: (v) => `workload: ${v} (${E.WORKLOADS[v].set}) - ${E.WORKLOADS[v].about}`,
  p: (v) => `policy: ${v}`,
  r: (v) => `cost model: one memory access costs ${v} arithmetic ops`,
};
function initPlay() {
  for (const k of Object.keys(PICK)) {
    const el = $(IDS[k]);
    for (const v of PICK[k]) el.append(h("option", { value: String(v), text: LABEL[k](v) }));
    el.addEventListener("change", () => { S[k] = k === "r" ? +el.value : el.value; draw(); setHash(); });
  }
}
const fmt = (x) => Math.round(x).toLocaleString("en-US");
function draw() {
  for (const k of Object.keys(IDS)) $(IDS[k]).value = String(S[k]);
  const p = { ...E.DEFAULT_COST, r: S.r }, r = E.run(S.w, S.p, p), m = r.m;
  const top = Math.max(...E.POLICIES.map((q) => E.run(S.w, q, p).m.bytes));
  const bars = E.POLICIES.map((q) => { const x = E.run(S.w, q, p).m; return `${q.padEnd(12)} [${"#".repeat(Math.max(1, Math.round((x.bytes / top) * 36))).padEnd(36, ".")}] ${String(Math.round(x.bytes / 1024)).padStart(5)} KB  ${String(x.kernels).padStart(2)} kernels${q === S.p ? "   <- shown" : ""}`; });
  const out = [
    `${S.w}: ${E.WORKLOADS[S.w].about}`, "",
    "buffer bytes moved by each policy (each buffer counted once per kernel that reads it, plus every output written):", ...bars, "",
    `nodes under the ${S.p} policy (BUFFER = stored, inlined = recomputed inside each kernel that uses it):`, ...E.graphLines(S.w, S.p, p).map((l) => "  " + l), "",
    `${m.kernels} kernel${m.kernels === 1 ? "" : "s"}, run by the interpreter:`, "", E.kernelText(S.w, S.p, p),
  ];
  into("#trace", document.createTextNode(out.join("\n")));
  into("#status", ...[["kernels", m.kernels], ["stored intermediates", `${m.interBuffers} (${Math.round(m.interBytes / 1024)} KB)`], ["bytes moved", `${fmt(m.bytes / 1024)} KB`], ["arithmetic ops", fmt(m.ops)], ["element loads", fmt(m.loads)], ["error vs float64", r.err.toExponential(1)], ["modeled cost", fmt(r.cost)]].map(([k, x]) => h("span", { class: "chip", text: `${k} ${x}` })));
}

// ---------- results ----------
function results() {
  const table = (title, head, rows, note) => [h("h2", { text: title }), h("div", { class: "table-scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((t) => h("th", { text: t })))), h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { text: String(c) }))))))), note ? h("p", { class: "fine", text: note }) : null];
  const out = [];
  out.push(...table("1. Every policy on every workload", ["Set", "Workload", "Policy", "Kernels", "Stored intermediates", "Intermediate KB", "Bytes moved KB", "Ops (thousands)", "Loads (thousands)"], E.scheduleTable(),
    "Counts are exact: the interpreter's executed counts equal the counts read off the kernels. Greedy uses the default cost model (memory access = 8 ops, launch = 2,000 ops)."));
  out.push(...table("2. Fusion against eager", ["Workload", "Kernels: eager -> elementwise -> full", "Bytes moved, full / eager", "Loads, full / eager", "Ops, elementwise / eager", "Ops, full / eager"], E.savingsTable(),
    "Fusion cuts kernels and bytes everywhere. It also repeats arithmetic wherever a node feeds more than one kernel: layernorm, softmax, attention and gated do more ops, and attention even loads more elements."));
  out.push(...table("3. The matmul product buffer", ["Workload", "Matmul", "Product buffer KB", "Eager", "Full", "Loads by a fused product (2 x M x N x K), thousands"], E.matmulTable().map((r) => [r[0], r[1], r[2], r[3], r[4], Math.round(r[5] / 100) / 10]),
    "A matmul here is a broadcast multiply followed by a sum over the last axis. Eager stores the whole M x N x K product. Fusing it into the sum never stores it."));
  out.push(...table("4. Numerical error against a float64 reference", ["Workload", "Eager error", "Elementwise error", "Elementwise vs eager", "Full error", "Full vs eager"], E.numericsTable(),
    "Error is the largest absolute difference over the largest absolute value. Buffers hold float32, and kernels compute in float64 inside a kernel, so fused results skip some float32 rounding. They are not bit-identical to eager."));
  out.push(...table("5. Modeled cost against the best choice of shared nodes", ["Set", "Workload", "Memory access costs (ops)", "Eager", "Elementwise", "Full", "Greedy"], E.costTable(),
    "1.00 is the cheapest schedule found by trying every subset of the shared nodes. Cost = ops + memory accesses x price + 2,000 x kernels. Values below 1 (layernorm eager at 0.5) are schedules outside the searched space."));
  out.push(...table("6. Shared nodes the best schedule stores", ["Workload", "Shared nodes", "Price 0.5", "Price 2", "Price 8", "Price 32"], E.sharedTable(),
    "A shared node feeds more than one kernel. Storing it saves arithmetic and costs memory traffic, so the best schedule stores fewer as memory gets dearer."));
  into("#results-grid", out);
}

// ---------- routing: #play/<workload>/<policy>/<price> ----------
function setHash() { if (!location.hash || location.hash.startsWith("#play")) history.replaceState(null, "", `#play/${S.w}/${S.p}/${S.r}`); }
function parse(hash) {
  const [tab, ...p] = hash.slice(1).split("/");
  if (tab !== "play") return;
  ["w", "p", "r"].forEach((k, i) => { const v = p[i]; if (v !== undefined && PICK[k].map(String).includes(v)) S[k] = k === "r" ? +v : v; });
}
let built = false;
function route() {
  const name = ["play", "results", "method"].includes(location.hash.slice(1).split("/")[0]) ? location.hash.slice(1).split("/")[0] : "play";
  if (name === "play") { parse(location.hash); draw(); }
  if (name === "results" && !built) { built = true; results(); }
  for (const a of document.querySelectorAll("nav .tab")) a.classList.toggle("on", a.dataset.tab === name);
  for (const s of document.querySelectorAll(".panel")) s.classList.toggle("hidden", s.id !== `tab-${name}`);
}
initPlay();
route();
addEventListener("hashchange", route);
