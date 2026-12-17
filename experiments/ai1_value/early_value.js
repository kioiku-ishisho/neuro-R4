// 前幾步的預期得分：同一開局，幾張地圖 × 4 種答案，每種 reps 次（亂數同 compare/shift），記第 0..T-1 步兩人的平均預期得分與成功率。
// 用法：node early_value.js 模型.json 1651 "藍方左:3:2,8;紅圓下:0:1,2" 200 6 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, seedArg, movesArg, repsArg, TArg, outPath] = process.argv.slice(2);
const seed = +seedArg, reps = +repsArg, T = +TArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model); const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const base = OH.reset(seed, P);
const maps = { '必敗原圖': base.pats };
for (const m of movesArg.split(';')) { const [n, k, xy] = m.split(':'); maps[n] = base.pats.map((p, j) => j === +k ? xy.split(',').map(Number) : p.slice()); }
const out = { seed, T, rows: [] };
for (const [mn, pats] of Object.entries(maps)) for (let k = 0; k < 4; k++) {
  const V = [[], []].map(() => Array.from({ length: T }, () => [])); let succ = 0;
  for (let r = 0; r < reps; r++) {
    let S = OH.clone(base); S.pats = pats.map(p => p.slice()); S.ans = [k >> 1, k & 1];
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    while (!S.done) {
      const a = [0, 0];
      for (let i = 0; i < 2; i++) {
        const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords)); h[i] = o.h;
        if (S.t < T) V[i][S.t].push(o.value);
        a[i] = OH.pick(OH.softmax(o.logits), OH.hashU(5000000 + seed * 1000 + r, S.t, i), false);
      }
      S = OH.step(S, a, P);
    }
    if (S.outcome === 1) succ++;
  }
  const mv = i => V[i].map(v => +(v.reduce((x, y) => x + y, 0) / v.length).toFixed(3));
  const row = { map: mn, ans: NAME[k], succ: succ / reps, v1P: mv(0), v2P: mv(1) };
  out.rows.push(row);
  console.log(mn.padEnd(6), '答案', NAME[k], '成', String(Math.round(row.succ * 100)).padStart(3) + '%', '| 1P', row.v1P.map(x => x.toFixed(2).padStart(5)).join(' '), '| 2P', row.v2P.map(x => x.toFixed(2).padStart(5)).join(' '));
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
