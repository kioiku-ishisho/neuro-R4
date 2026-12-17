// AI 1 × AI 1 原規則：每人每步（還沒站定、局還沒結束）記 t、與隊友的 Chebyshev / 曼哈頓距離、看不看得到、預期得分。
// 距離用「這一步做決定前」的位置，與網路當下看到的輸入一致。
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, outPath] = process.argv.slice(2);
const nGames = +nArg || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const rows = []; // [seed, t, player, cheb, manh, vis, value, outcome]
for (let seed = 1; seed <= nGames; seed++) {
  let S = OH.reset(seed, P);
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  const start = rows.length;
  while (!S.done) {
    const acts = [0, 0];
    for (let i = 0; i < 2; i++) {
      const o = OH.observe(S, i, P, net.useCoords);
      const out = OH.forward(net, h[i], o);
      h[i] = out.h;
      acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(seed, S.t, i), false);
      if (!S.locked[i]) {
        const a = S.pos[i], b = S.pos[1 - i];
        const dx = Math.abs(a[0] - b[0]), dy = Math.abs(a[1] - b[1]);
        rows.push([seed, S.t, i, Math.max(dx, dy), dx + dy, o[610], +out.value.toFixed(5), 0]);
      }
    }
    S = OH.step(S, acts, P);
  }
  for (let r = start; r < rows.length; r++) rows[r][7] = S.outcome;
}
fs.writeFileSync(outPath, JSON.stringify(rows));
console.log('rows', rows.length);
