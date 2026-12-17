// AI 1 × AI 1：每人站定那一步，網路輸出的預期得分（value）。
// 遊戲與網路用檢視器同一份程式（core.js 由 2-viewer/index.html 抽出）；開局 reset(seed)、抽樣 hashU(seed,t,i)，與網頁「看 AI 玩」相同。
const OH = require('./core.js');
const fs = require('fs');
const path = process.argv[2];
const nGames = +process.argv[3] || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const P = model.level_params;
const net = OH.loadNet(model);
const rows = [];
for (let seed = 1; seed <= nGames; seed++) {
  let S = OH.reset(seed, P);
  let h = [new Float64Array(net.H), new Float64Array(net.H)];
  const lock = [null, null];
  while (!S.done) {
    const acts = [0, 0], vals = [0, 0];
    for (let i = 0; i < 2; i++) {
      const out = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
      h[i] = out.h; vals[i] = out.value;
      acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(seed, S.t, i), false);
    }
    const S2 = OH.step(S, acts, P);
    for (let i = 0; i < 2; i++)
      if (!S.locked[i] && S2.locked[i]) lock[i] = { t: S.t, v: vals[i], pat: S2.lockPat[i] };
    S = S2;
  }
  const k = OH.ansK(S);
  for (let i = 0; i < 2; i++) if (lock[i]) {
    const other = lock[1 - i];
    rows.push({ seed, player: i, outcome: S.outcome, t: lock[i].t, v: lock[i].v,
      kind: lock[i].pat === k ? 'treasure' : lock[i].pat === 3 - k ? 'opposite' : 'other',
      order: !other ? 'only' : other.t < lock[i].t ? 'second' : other.t > lock[i].t ? 'first' : 'same' });
  }
}
fs.writeFileSync(process.argv[4], JSON.stringify(rows));
const oc = {}; rows.forEach(r => { oc[r.outcome] = (oc[r.outcome] || 0) + 1; });
console.log('locks', rows.length, 'by outcome', oc);
