// behaviour locks: every number the README and the Results tab quote.
import * as E from "../docs/eval.js";

let failed = 0;
function ok(c, name) { if (!c) { failed++; console.error("FAIL " + name); } }
const eq = (a, b, name) => ok(JSON.stringify(a) === JSON.stringify(b), `${name}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);

eq(E.scheduleTable(), [["Dev","mlp","eager",12,11,1184,2472.5,565.2,843.8],["Dev","mlp","elementwise",3,2,1040,2136.5,565.2,794.6],["Dev","mlp","full",2,1,16,88.5,565.2,532.5],["Dev","mlp","greedy",2,1,16,88.5,565.2,532.5],["Dev","layernorm","eager",11,10,257.5,773,114.9,180.5],["Dev","layernorm","elementwise",4,3,64.5,387.3,213,147.5],["Dev","layernorm","full",3,2,0.5,259.3,213,131.1],["Dev","layernorm","greedy",3,2,0.5,259.3,213,131.1],["Dev","softmax","eager",5,4,128.5,513,81.9,114.7],["Dev","softmax","elementwise",4,3,64.5,385,81.9,98.3],["Dev","softmax","full",3,2,0.5,257.3,114.7,98.3],["Dev","softmax","greedy",3,2,0.5,257.3,114.7,98.3],["Held-out","attention","eager",11,10,152.3,324.5,72.7,108.5],["Held-out","attention","elementwise",8,7,140.3,300.5,88.1,120.8],["Held-out","attention","full",4,3,4.3,36.6,155.6,119.8],["Held-out","attention","greedy",6,5,12.3,44.5,88.1,88.1],["Held-out","adam","eager",12,9,144,448,49.2,65.5],["Held-out","adam","elementwise",3,0,0,160,49.2,28.7],["Held-out","adam","full",3,0,0,160,49.2,28.7],["Held-out","adam","greedy",3,0,0,160,49.2,28.7],["Held-out","gated","eager",14,13,289,770.5,90.3,131.3],["Held-out","gated","elementwise",3,2,32.3,225,122.9,57.3],["Held-out","gated","full",2,1,0.3,161,122.9,49.2],["Held-out","gated","greedy",2,1,0.3,161,122.9,49.2]], "scheduleTable");
eq(E.savingsTable(), [["mlp","12 -> 3 -> 2",0.04,0.63,1,1],["layernorm","11 -> 4 -> 3",0.34,0.73,1.85,1.85],["softmax","5 -> 4 -> 3",0.5,0.86,1,1.4],["attention","11 -> 8 -> 4",0.11,1.1,1.21,2.14],["adam","12 -> 3 -> 3",0.36,0.44,1,1],["gated","14 -> 3 -> 2",0.21,0.37,1.36,1.36]], "savingsTable");
eq(E.matmulTable(), [["mlp","32x64 @ 64x128",1024,"stored","inlined",524288],["attention","32x16 @ 16x32",64,"stored","inlined",32768],["attention","32x32 @ 32x16",64,"stored","inlined",32768]], "matmulTable");
eq(E.numericsTable(), [["mlp","9.5e-8","7.1e-8","differs","6.1e-8","differs"],["layernorm","1.1e-7","4.8e-8","differs","4.8e-8","differs"],["softmax","7.3e-8","7.3e-8","differs","6.7e-8","differs"],["attention","8.4e-8","6.3e-8","differs","4.3e-8","differs"],["adam","5.5e-8","5.5e-8","differs","5.5e-8","differs"],["gated","1.1e-7","4.3e-8","differs","4.1e-8","differs"]], "numericsTable");
eq(E.costTable(), [["Dev","mlp",0.5,1.39,1.31,1,1],["Dev","mlp",2,1.75,1.64,1,1],["Dev","mlp",8,2,1.86,1,1],["Dev","mlp",32,2.09,1.94,1,1],["Dev","layernorm",0.5,0.99,1.15,1.08,1],["Dev","layernorm",2,1.29,1.13,1,1],["Dev","layernorm",8,1.6,1.19,1,1],["Dev","layernorm",32,1.73,1.21,1,1],["Dev","softmax",0.5,1.12,1,1.15,1],["Dev","softmax",2,1.2,1.01,1,1],["Dev","softmax",8,1.35,1.1,1,1],["Dev","softmax",32,1.41,1.13,1,1],["Held-out","attention",0.5,1.16,1.26,1.54,1],["Held-out","attention",2,1.39,1.49,1.44,1.01],["Held-out","attention",8,1.55,1.65,1.37,1.01],["Held-out","attention",32,1.61,1.71,1.35,1.01],["Held-out","adam",0.5,1.73,1,1,1],["Held-out","adam",2,2.21,1,1,1],["Held-out","adam",8,2.59,1,1,1],["Held-out","adam",32,2.74,1,1,1],["Held-out","gated",0.5,1.47,1.08,1.01,1],["Held-out","gated",2,2.26,1.14,1,1],["Held-out","gated",8,3.11,1.23,1,1],["Held-out","gated",32,3.54,1.27,1,1]], "costTable");
eq(E.sharedTable(), [["mlp",1,"0 of 1","0 of 1","0 of 1","0 of 1"],["layernorm",1,"1 of 1","0 of 1","0 of 1","0 of 1"],["softmax",1,"1 of 1","0 of 1","0 of 1","0 of 1"],["attention",2,"1 of 2","1 of 2","1 of 2","1 of 2"],["adam",0,"-","-","-","-"],["gated",2,"1 of 2","0 of 2","0 of 2","0 of 2"]], "sharedTable");
eq(E.summary(), {"rows":24,"greedyOptimal":21,"greedyWorst":1.01,"fullWorst":1.54}, "summary");

// headline properties, checked on the live values
const run = (n, p) => E.run(n, p), sch = E.scheduleTable(), row = (n, p) => sch.find((r) => r[1] === n && r[2] === p);
for (const n of E.NAMES) {
  ok(run(n, "eager").m.bytes > run(n, "full").m.bytes, `${n}: full fusion moves fewer buffer bytes than eager`);
  ok(run(n, "full").m.interBytes < run(n, "eager").m.interBytes / 2, `${n}: full fusion stores less than half the intermediate bytes`);
}
for (const n of ["layernorm", "softmax", "attention", "gated"]) ok(run(n, "full").m.ops > run(n, "eager").m.ops, `${n}: full fusion does more arithmetic than eager (recompute)`);
for (const n of ["mlp", "adam"]) ok(run(n, "full").m.ops === run(n, "eager").m.ops, `${n}: full fusion does the same arithmetic as eager`);
ok(run("attention", "full").m.loads > run("attention", "eager").m.loads, "attention: full fusion loads more elements than eager, a negative result kept on purpose");
ok(["mlp", "layernorm", "softmax", "adam", "gated"].every((n) => run(n, "full").m.loads < run(n, "eager").m.loads), "the other five load fewer elements under full fusion");
ok(E.NAMES.every((n) => run(n, "full").err <= run(n, "eager").err), "float32 error against float64 never rises under full fusion");
ok(E.NAMES.filter((n) => run(n, "full").err < run(n, "eager").err).length === 5, "and falls on five of six workloads (adam is equal to display precision)");
ok(E.NAMES.every((n) => run(n, "eager").err < 2e-7 && run(n, "full").err < 2e-7), "every error is below 2e-7");
ok(E.NAMES.every((n) => ["elementwise", "full"].every((p) => run(n, p).outs.some((o, i) => o.some((v, j) => v !== run(n, "eager").outs[i][j])))), "fused results are not bit-identical to eager (intermediates are not rounded to float32)");
const mt = E.matmulTable(); ok(mt.length === 3 && mt.every((r) => r[3] === "stored" && r[4] === "inlined"), "three matmuls: the product is stored by eager and never by full fusion");
ok(mt[0][2] / E.run("mlp", "eager").m.interBytes * 1024 > 0.4, "the mlp product buffer is the largest single intermediate");
const ct = E.costTable(), sm = E.summary();
ok(sm.greedyWorst <= 1.01 && sm.greedyOptimal === 21, "greedy is within 1% of the best subset on all 24 cases and equal on 21");
ok(ct.every((r) => r[6] <= r[5] || r[1] === "adam"), "greedy never costs more than full fusion");
ok(ct.filter((r) => r[3] < 1).length === 1 && ct.find((r) => r[3] < 1)[1] === "layernorm", "only one case beats the subset optimum with eager: layernorm at r=0.5 (outside the searched space, reported)");
const sh = E.sharedTable(); ok(sh.every((r) => r.slice(2).every((c, i, a) => c === "-" || i === 0 || parseInt(c) <= parseInt(a[i - 1]))), "the optimum stores fewer shared nodes as memory gets dearer");
// the README's explanation of attention's extra loads, read off the kernels
{
  const ks = E.run("attention", "full").kernels, last = ks[ks.length - 1], eg = E.run("attention", "eager").kernels.slice(-2);
  const loads = (k) => k.shape.reduce((a, b) => a * b, 1) * k.K * k.instrs.filter((i) => i.op === "load").length;
  ok(last.red === "sum" && last.K === 32 && last.shape.join() === "32,16,1" && loads(last) === 81920, "attention full: the last kernel is the second matmul with the softmax inside, 81,920 loads");
  ok(eg.map(loads).reduce((a, b) => a + b, 0) === 49152, "attention eager: the second matmul's two kernels load 49,152");
}
console.log(failed ? `parity: ${failed} FAILURES` : "parity: all locks hold");
process.exit(failed ? 1 : 0);
