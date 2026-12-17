// AI 1 × AI 1：每人每步（還沒站定）記 t、Chebyshev 距離、看不看得到、預期得分、結果，
// 以及「自己靠近的圖案格」與「隊友靠近的圖案格」（Chebyshev ≤ 1，即圖案格的 3×3 內；取最近的，同距取編號小的；沒有 = -1）。
// 條件：normal（原規則）或 full（全視野，level_params.full_view = true）。遊戲規則相同，開局與亂數相同。
const OH = require('./core.js');
const fs = require('fs');
const [path, cond, nArg, outPath] = process.argv.slice(2);
const nGames = +nArg || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = cond === 'full' ? { ...model.level_params, full_view: true } : { ...model.level_params };
function nearPat(S, p) {
  let best = -1, bd = 2;
  S.pats.forEach((q, k) => { const d = OH.cheb(p, q); if (d <= 1 && d < bd) { bd = d; best = k; } });
  return best;
}
const rows = []; // [seed, t, player, cheb, vis, value, outcome, myPat, partnerPat, ansK]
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
      if (!S.locked[i]) rows.push([seed, S.t, i, OH.cheb(S.pos[i], S.pos[1 - i]), o[610], +out.value.toFixed(5), 0,
        nearPat(S, S.pos[i]), nearPat(S, S.pos[1 - i]), OH.ansK(S)]);
    }
    S = OH.step(S, acts, P);
  }
  for (let r = start; r < rows.length; r++) rows[r][6] = S.outcome;
}
fs.writeFileSync(outPath, JSON.stringify(rows));
const oc = { 1: 0, 2: 0, 3: 0 }; const seen = new Set();
rows.forEach(r => { if (!seen.has(r[0])) { seen.add(r[0]); oc[r[6]]++; } });
console.log(cond, 'rows', rows.length, 'outcomes', JSON.stringify(oc));
