// 第 4 步：開局固定（地形、答案、兩人起點都不變），只換動作抽樣的亂數，重玩 reps 次，看成功率。
// 開局依「兩人第 0 步預期得分平均」排序後分 10 等分，每等分均勻挑 perBin 個。
// 動作亂數：hashU(actSeed, t, i)，actSeed = 1,000,000 + 開局 seed × 1000 + 第幾次（與原本 2000 局用的亂數不重疊）。
const OH = require('./core.js');
const fs = require('fs');
const [path, perBinArg, repsArg, outPath] = process.argv.slice(2);
const perBin = +perBinArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const A = JSON.parse(fs.readFileSync('data/t0feat2.json', 'utf8'));
const by = {}; A.forEach(r => { (by[r.seed] = by[r.seed] || []).push(r); });
const G = Object.values(by).map(v => ({ seed: v[0].seed, v0: (v[0].v0 + v[1].v0) / 2, o: v[0].outcome, scol: v[0].scol, sshp: v[0].sshp, minpair: v[0].minpair }))
  .sort((a, b) => a.v0 - b.v0);
const picks = [];
for (let d = 0; d < 10; d++) {
  const g = G.slice(d * G.length / 10, (d + 1) * G.length / 10);
  for (let j = 0; j < perBin; j++) picks.push({ ...g[Math.floor((j + 0.5) * g.length / perBin)], decile: d });
}
const res = [];
for (const pk of picks) {
  const cnt = { 1: 0, 2: 0, 3: 0 };
  for (let r = 0; r < reps; r++) {
    const actSeed = 1000000 + pk.seed * 1000 + r;
    let S = OH.reset(pk.seed, P);
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    while (!S.done) {
      const acts = [0, 0];
      for (let i = 0; i < 2; i++) {
        const out = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
        h[i] = out.h;
        acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(actSeed, S.t, i), false);
      }
      S = OH.step(S, acts, P);
    }
    cnt[S.outcome]++;
  }
  res.push({ ...pk, reps, succ: cnt[1] / reps, wrong: cnt[2] / reps, to: cnt[3] / reps });
  process.stdout.write('.');
}
fs.writeFileSync(outPath, JSON.stringify(res));
console.log('\nopenings', res.length);
