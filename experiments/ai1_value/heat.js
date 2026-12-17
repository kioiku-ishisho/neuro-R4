// 固定地形（四個圖案格位置），把自己放到每一個非圖案格，算第 0 步的預期得分。
// 1P 用顏色線索（紅 0／藍 1），2P 用形狀線索（圓 0／方 1）；隊友欄位清空（第 0 步實際上一定看不到隊友）。
// 輸出：指定 seeds 的完整 10×10 熱圖；另外對前 nVar 個開局做變異分解（起點之間 vs 地形之間）。
const OH = require('./core.js');
const fs = require('fs');
const [path, seedsArg, nVarArg, outPath] = process.argv.slice(2);
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const H0 = new Float64Array(net.H);
function grid(pats, player, hint) {
  const g = [];
  for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) {
    if (pats.some(q => q[0] === x && q[1] === y)) { g.push(null); continue; }
    const ans = player === 0 ? [hint, 0] : [0, hint];
    const S = { pats, ans, pos: player === 0 ? [[x, y], [0, 0]] : [[0, 0], [x, y]], stays: [0, 0], locked: [false, false], lockPat: [-1, -1], t: 0, done: false, outcome: 0 };
    const o = OH.observe(S, player, P, net.useCoords);
    o.fill(0, OH.OBS.PARTNER, OH.OBS.PARTNER + 100); o[608] = 0; o[609] = 0; o[610] = 0;
    g.push(+OH.forward(net, H0, o).value.toFixed(4));
  }
  return g;
}
const out = { maps: {}, var: null };
for (const s of seedsArg.split(',').map(Number)) {
  const pats = OH.reset(s, P).pats;
  out.maps[s] = { pats, g: [[0, 0], [0, 1], [1, 0], [1, 1]].map(([pl, h]) => ({ player: pl, hint: h, g: grid(pats, pl, h) })) };
}
// 變異分解：每個 (地形, 玩家, 線索) 內，起點之間的變異；以及這些平均值在地形之間的變異
const nVar = +nVarArg;
let within = 0, wn = 0; const means = [];
for (let s = 1; s <= nVar; s++) {
  const pats = OH.reset(s, P).pats;
  for (const [pl, h] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
    const v = grid(pats, pl, h).filter(x => x !== null);
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    within += v.reduce((a, b) => a + (b - m) ** 2, 0); wn += v.length; means.push(m);
  }
}
const gm = means.reduce((a, b) => a + b, 0) / means.length;
out.var = { nLayouts: nVar, sd_within_start: Math.sqrt(within / wn), sd_between_layout_hint: Math.sqrt(means.reduce((a, b) => a + (b - gm) ** 2, 0) / means.length) };
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(JSON.stringify(out.var));
for (const s in out.maps) console.log(s, out.maps[s].g.map(m => { const v = m.g.filter(x => x !== null); return 'P' + (m.player + 1) + 'h' + m.hint + ' min ' + Math.min(...v).toFixed(2) + ' max ' + Math.max(...v).toFixed(2); }).join(' | '));
