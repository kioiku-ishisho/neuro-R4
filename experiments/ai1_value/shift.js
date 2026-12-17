// 只動一格：必敗開局的地圖，一次把一個圖案格往上／下／左／右移一格（其他三格、起點、答案不變），
// 每張地圖重玩 reps 次，看成功率怎麼變。答案用開局原本的答案。
// 動作亂數與 compare.js 相同：hashU(5,000,000 + seed*1000 + r, t, i)。
// 移到格外、撞到其他圖案格或任一人的起點的方向跳過。
// 用法：node shift.js 模型.json 1651,1639,1211 200 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, seedsArg, repsArg, outPath] = process.argv.slice(2);
const reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const DIRS = [['上', 0, -1], ['下', 0, 1], ['左', -1, 0], ['右', 1, 0]];
const eq = (p, q) => p[0] === q[0] && p[1] === q[1];

function run(base, pats, seed) {
  const c = { 1: 0, 2: 0, 3: 0 }, combos = {}, lockT = [[], []];
  for (let r = 0; r < reps; r++) {
    let S = OH.clone(base); S.pats = pats.map(p => p.slice());
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    while (!S.done) {
      const acts = [0, 0];
      for (let i = 0; i < 2; i++) {
        const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
        h[i] = o.h;
        acts[i] = OH.pick(OH.softmax(o.logits), OH.hashU(5000000 + seed * 1000 + r, S.t, i), false);
      }
      S = OH.step(S, acts, P);
    }
    c[S.outcome]++;
    const key = S.lockPat.map(k => k < 0 ? '沒站' : NAME[k]).join('+');
    combos[key] = (combos[key] || 0) + 1;
  }
  return { succ: c[1] / reps, wrong: c[2] / reps, to: c[3] / reps,
    combos: Object.entries(combos).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => [k, v / reps]) };
}

const out = {};
for (const seed of seedsArg.split(',').map(Number)) {
  const base = OH.reset(seed, P);
  const res = { ans: NAME[OH.ansK(base)], pats: base.pats, starts: base.pos, original: run(base, base.pats, seed), moves: [] };
  for (let k = 0; k < 4; k++) for (const [dn, dx, dy] of DIRS) {
    const q = [base.pats[k][0] + dx, base.pats[k][1] + dy];
    if (q[0] < 0 || q[1] < 0 || q[0] > 9 || q[1] > 9) continue;
    if (base.pats.some(p => eq(p, q)) || base.pos.some(p => eq(p, q))) continue;
    const pats = base.pats.map(p => p.slice()); pats[k] = q;
    res.moves.push({ cell: NAME[k], dir: dn, from: base.pats[k], dest: q, ...run(base, pats, seed) });
  }
  out[seed] = res;
  console.log('seed', seed, '答案', res.ans, '原本', Math.round(res.original.succ * 100) + '%');
  for (const m of res.moves) console.log(`  ${m.cell}(${m.from})→${m.dir}(${m.dest})  成${Math.round(m.succ * 100)}% 錯${Math.round(m.wrong * 100)}% 時${Math.round(m.to * 100)}%  ${m.combos.map(([a, v]) => a + ' ' + Math.round(v * 100) + '%').join(', ')}`);
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
