// 每個 AI 自己配自己，seed 1..n 的一般成功率（與 dist2.js 同一套開局與亂數 hashU(seed, t, 玩家)）。
// 用來當必敗開局（fail.js）的對照：分辨「開局對所有 AI 都難」和「這個 AI 本來就比較弱」。
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, outPath] = process.argv.slice(2);
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const n = +nArg || 2000;
const c = { 1: 0, 2: 0, 3: 0 };
for (let seed = 1; seed <= n; seed++) {
  let S = OH.reset(seed, P);
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  while (!S.done) {
    const acts = [0, 0];
    for (let i = 0; i < 2; i++) {
      const out = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
      h[i] = out.h;
      acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(seed, S.t, i), false);
    }
    S = OH.step(S, acts, P);
  }
  c[S.outcome]++;
}
const res = { model: path, n, succ: c[1] / n, wrong: c[2] / n, to: c[3] / n };
fs.writeFileSync(outPath, JSON.stringify(res));
console.log(JSON.stringify(res));
