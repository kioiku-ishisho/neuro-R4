// 必敗開局拆解。對每個開局 seed：
// (a) 原開局重玩 reps 次：結果、兩人站定在哪一格的組合、各自第幾步站定、典型路徑（第一次重玩）
// (b) 地形 + 答案不變、換起點（隨機兩個合法起點）reps 次
// (c) 地形 + 起點不變、換答案（4 種答案各 reps 次）
// 動作亂數：hashU(actSeed, t, i)，actSeed 與之前不重疊。
const OH = require('./core.js');
const fs = require('fs');
const [path, seedsArg, repsArg, outPath] = process.argv.slice(2);
const reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
function play(S0, actSeed, keepPath) {
  let S = OH.clone(S0);
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  const path = keepPath ? [S.pos.map(p => p.slice())] : null;
  const lockT = [-1, -1];
  while (!S.done) {
    const acts = [0, 0];
    for (let i = 0; i < 2; i++) {
      const out = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
      h[i] = out.h;
      acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(actSeed, S.t, i), false);
    }
    const S2 = OH.step(S, acts, P);
    for (let i = 0; i < 2; i++) if (!S.locked[i] && S2.locked[i]) lockT[i] = S2.t;
    S = S2;
    if (path) path.push(S.pos.map(p => p.slice()));
  }
  return { o: S.outcome, lp: S.lockPat.slice(), lockT, path };
}
function summarize(list) {
  const c = { 1: 0, 2: 0, 3: 0 }, combos = {};
  for (const r of list) {
    c[r.o]++;
    const key = (r.lp[0] < 0 ? '沒站' : NAME[r.lp[0]]) + '+' + (r.lp[1] < 0 ? '沒站' : NAME[r.lp[1]]);
    combos[key] = (combos[key] || 0) + 1;
  }
  const n = list.length;
  return { n, succ: c[1] / n, wrong: c[2] / n, to: c[3] / n,
    combos: Object.entries(combos).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, v]) => [k, +(v / n).toFixed(3)]) };
}
const out = {};
for (const seed of seedsArg.split(',').map(Number)) {
  const S0 = OH.reset(seed, P);
  const k = OH.ansK(S0);
  const a = [];
  for (let r = 0; r < reps; r++) a.push(play(S0, 2000000 + seed * 1000 + r, r < 3));
  // (b) 換起點
  const rng = OH.mulberry32(seed * 7 + 13);
  const free = []; for (let c = 0; c < 100; c++) { const p = [c % 10, Math.floor(c / 10)]; if (!S0.pats.some(q => q[0] === p[0] && q[1] === p[1])) free.push(p); }
  const b = [];
  for (let r = 0; r < reps; r++) {
    const A = free[Math.floor(rng() * free.length)];
    const okB = free.filter(q => OH.cheb(q, A) >= P.min_start_dist);
    const B = okB[Math.floor(rng() * okB.length)];
    const S = OH.clone(S0); S.pos = [A.slice(), B.slice()];
    b.push(play(S, 3000000 + seed * 1000 + r, false));
  }
  // (c) 換答案
  const c = {};
  for (let kk = 0; kk < 4; kk++) {
    const S = OH.clone(S0); S.ans = [kk >> 1, kk & 1];
    const l = []; for (let r = 0; r < reps; r++) l.push(play(S, 4000000 + seed * 1000 + r, false));
    c[NAME[kk]] = summarize(l);
  }
  out[seed] = { pats: S0.pats, ans: NAME[k], partnerCell: NAME[3 - k], starts: S0.pos,
    original: summarize(a), lockT: a.map(r => r.lockT), paths: a.slice(0, 3).map(r => ({ o: r.o, lp: r.lp.map(x => x < 0 ? '沒站' : NAME[x]), path: r.path })),
    newStarts: summarize(b), byAnswer: c };
  console.log('seed', seed, 'ans', NAME[k], JSON.stringify(out[seed].original), '\n  newStarts', JSON.stringify(out[seed].newStarts),
    '\n  byAnswer', Object.entries(c).map(([kk, v]) => kk + ' succ ' + v.succ.toFixed(2) + ' top ' + v.combos[0][0]).join(' | '));
}
fs.writeFileSync(outPath, JSON.stringify(out));
