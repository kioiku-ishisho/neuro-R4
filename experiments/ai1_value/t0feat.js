// 第 0 步預期得分 vs 地形特徵。開局與之前相同（reset(seed)，seed 1..N），結果取自 d2_normal.json。
// 第 0 步：記憶為 0、隊友一定在視野外（min_start_dist 4 > 視野 3），所以預期得分只由 地形 + 自己起點 + 自己線索 決定。
// 圖案格編號 k：顏色 = k>>1，形狀 = k&1；答案 kstar = ans[0]*2 + ans[1]；成功 = 兩人站 kstar 與 3-kstar。
// 1P 的候選格 = 跟自己顏色相同的兩格；2P 的候選格 = 跟自己形狀相同的兩格。
// 距離用曼哈頓（只能上下左右走，= 走過去最少步數，不計擋路）。
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, outPath] = process.argv.slice(2);
const nGames = +nArg || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const outcome = {};
for (const r of JSON.parse(fs.readFileSync('data/d2_normal.json', 'utf8'))) outcome[r[0]] = r[6];
const man = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
const rows = [];
for (let seed = 1; seed <= nGames; seed++) {
  const S = OH.reset(seed, P);
  const k = OH.ansK(S), pats = S.pats;
  let disp = 0; for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) disp += man(pats[a], pats[b]); disp /= 6;
  for (let i = 0; i < 2; i++) {
    const me = S.pos[i];
    const isCand = q => i === 0 ? (q >> 1) === S.ans[0] : (q & 1) === S.ans[1];
    const cand = [0, 1, 2, 3].filter(isCand), non = [0, 1, 2, 3].filter(q => !isCand(q));
    const dc = cand.map(q => man(me, pats[q])).sort((a, b) => a - b);
    const dn = non.map(q => man(me, pats[q])).sort((a, b) => a - b);
    const out = OH.forward(net, new Float64Array(net.H), OH.observe(S, i, P, net.useCoords));
    const vis = OH.observe(S, i, P, net.useCoords)[610];
    rows.push({ seed, player: i, outcome: outcome[seed], v0: out.value, vis0: vis,
      cand_near: dc[0], cand_far: dc[1], cand_between: man(pats[cand[0]], pats[cand[1]]),
      non_near: dn[0], disp, correct_pair: man(pats[k], pats[3 - k]),
      wall: Math.min(me[0], me[1], 9 - me[0], 9 - me[1]), center: Math.abs(me[0] - 4.5) + Math.abs(me[1] - 4.5),
      partner_dist: man(me, S.pos[1 - i]) });
  }
}
fs.writeFileSync(outPath, JSON.stringify(rows));
console.log('rows', rows.length, 'any partner visible at t0:', rows.some(r => r.vis0 > 0));
