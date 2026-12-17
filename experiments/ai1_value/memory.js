// 第 3 步：網路的 128 個記憶數字（GRU 的 h）裡找不找得到線索。
// (1) 讀心器：其他開局（seed 1..N，排除要看的開局），每局照原答案玩一次（亂數同 dist2.js），記每人在第 TS 步之後的 h；
//     奇數 seed 訓練、偶數 seed 測試；每個步數各學一個邏輯斯迴歸：1P 的 h → 顏色線索、2P 的 h → 形狀線索。
// (2) 看指定開局：必敗原圖與救回的地圖 × 4 種答案 × reps 次（亂數同 compare/shift），讀心器猜對線索的平均機率。
// (3) 第 0 步（還沒抽亂數，結果固定）：換自己的線索時，h 變了多少（距離）、讀心器方向上差多少、動作機率變了多少（總變異），
//     跟測試開局的分布比（百分位）。
// 用法：node memory.js 模型.json 2000 1651 "藍方左:3:2,8;紅圓下:0:1,2" 200 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, seedArg, movesArg, repsArg, outPath] = process.argv.slice(2);
const nGames = +nArg, seed0 = +seedArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model); const P = model.level_params; const H = net.H;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const TS = [0, 1, 2, 5, 10, 20];

// 玩一局，回傳每人在 TS 各步之後的 h（還沒站定才記）
function play(S0, actSeed) {
  let S = OH.clone(S0); const h = [new Float64Array(H), new Float64Array(H)];
  const rec = [{}, {}]; const p0 = [null, null];
  while (!S.done) {
    const acts = [0, 0];
    for (let i = 0; i < 2; i++) {
      const lk = S.locked[i];
      const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords)); h[i] = o.h;
      const pr = OH.softmax(o.logits); if (S.t === 0) p0[i] = pr;
      if (TS.includes(S.t) && !lk) rec[i][S.t] = Array.from(o.h);
      acts[i] = OH.pick(pr, OH.hashU(actSeed, S.t, i), false);
    }
    S = OH.step(S, acts, P);
  }
  return { rec, o: S.outcome, p0 };
}

// 邏輯斯迴歸（標準化 + L2，批次梯度下降）
function fitLogit(X, y, lam = 1e-3, iters = 400, lr = 0.5) {
  const d = X[0].length, n = X.length;
  const mu = new Float64Array(d), sd = new Float64Array(d);
  X.forEach(x => x.forEach((v, j) => mu[j] += v / n));
  X.forEach(x => x.forEach((v, j) => sd[j] += (v - mu[j]) ** 2 / n));
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) + 1e-6;
  const Z = X.map(x => x.map((v, j) => (v - mu[j]) / sd[j]));
  const w = new Float64Array(d); let b = 0;
  for (let it = 0; it < iters; it++) {
    const gw = new Float64Array(d); let gb = 0;
    for (let k = 0; k < n; k++) { let s = b; for (let j = 0; j < d; j++) s += w[j] * Z[k][j]; const e = 1 / (1 + Math.exp(-s)) - y[k]; gb += e; for (let j = 0; j < d; j++) gw[j] += e * Z[k][j]; }
    for (let j = 0; j < d; j++) w[j] -= lr * (gw[j] / n + lam * w[j]); b -= lr * gb / n;
  }
  const z = x => x.map((v, j) => (v - mu[j]) / sd[j]);
  const score = x => { const q = z(x); let s = b; for (let j = 0; j < d; j++) s += w[j] * q[j]; return s; };
  return { prob: x => 1 / (1 + Math.exp(-score(x))), score };
}

// (1) 讀心器
const data = { train: [[], []], test: [[], []] };   // [player][{t, h, y}]
const t0stats = [];                                   // 測試開局第 0 步的「換線索」差異
const flipStats = (S0, i) => {
  const out = [0, 1].map(c => { const S = OH.clone(S0); S.ans = i === 0 ? [c, S0.ans[1]] : [S0.ans[0], c];
    const o = OH.forward(net, new Float64Array(H), OH.observe(S, i, P, net.useCoords)); return { h: o.h, p: OH.softmax(o.logits) }; });
  let dist = 0; for (let j = 0; j < H; j++) dist += (out[0].h[j] - out[1].h[j]) ** 2;
  let tv = 0; for (let a = 0; a < 5; a++) tv += Math.abs(out[0].p[a] - out[1].p[a]) / 2;
  return { dist: Math.sqrt(dist), tv, h: out.map(x => Array.from(x.h)) };
};
for (let s = 1; s <= nGames; s++) {
  if (s === seed0) continue;
  const S0 = OH.reset(s, P); const g = play(S0, s);
  const part = s % 2 ? 'train' : 'test';
  for (let i = 0; i < 2; i++) for (const t of TS) if (g.rec[i][t]) data[part][i].push({ t, h: g.rec[i][t], y: S0.ans[i] });
  if (part === 'test') t0stats.push({ s, f: [flipStats(S0, 0), flipStats(S0, 1)] });
}
const dec = [0, 1].map(i => Object.fromEntries(TS.map(t => {
  const tr = data.train[i].filter(r => r.t === t), te = data.test[i].filter(r => r.t === t);
  const m = fitLogit(tr.map(r => r.h), tr.map(r => r.y));
  const acc = te.filter(r => (m.prob(r.h) > 0.5 ? 1 : 0) === r.y).length / te.length;
  const pc = te.reduce((a, r) => a + (r.y ? m.prob(r.h) : 1 - m.prob(r.h)), 0) / te.length;
  return [t, { m, acc, pc, nTrain: tr.length, nTest: te.length }];
})));
const out = { decoder: {}, target: {}, t0: {} };
for (const [i, lab] of [[0, '1P顏色'], [1, '2P形狀']]) {
  out.decoder[lab] = TS.map(t => ({ t, acc: +dec[i][t].acc.toFixed(3), pCorrect: +dec[i][t].pc.toFixed(3), nTest: dec[i][t].nTest }));
  console.log(`讀心器 ${lab}（測試開局）猜對率 第${TS.join('/')}步: ${out.decoder[lab].map(x => Math.round(x.acc * 100) + '%').join(' ')}（平均猜對機率 ${out.decoder[lab].map(x => x.pCorrect.toFixed(2)).join(' ')}）`);
}

// (2) 看指定開局
const base = OH.reset(seed0, P);
const maps = { '必敗原圖': base.pats };
for (const m of movesArg.split(';')) { const [n, k, xy] = m.split(':'); maps[n] = base.pats.map((p, j) => j === +k ? xy.split(',').map(Number) : p.slice()); }
for (const [mn, pats] of Object.entries(maps)) {
  out.target[mn] = {};
  for (let k = 0; k < 4; k++) {
    const S0 = OH.clone(base); S0.pats = pats.map(p => p.slice()); S0.ans = [k >> 1, k & 1];
    const acc = [0, 1].map(() => Object.fromEntries(TS.map(t => [t, []]))); let succ = 0;
    for (let r = 0; r < reps; r++) {
      const g = play(S0, 5000000 + seed0 * 1000 + r); if (g.o === 1) succ++;
      for (let i = 0; i < 2; i++) for (const t of TS) if (g.rec[i][t]) { const p = dec[i][t].m.prob(g.rec[i][t]); acc[i][t].push(S0.ans[i] ? p : 1 - p); }
    }
    const mean = a => a.length >= 20 ? +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(3) : null;
    const row = { succ: succ / reps, '1P': TS.map(t => mean(acc[0][t])), '2P': TS.map(t => mean(acc[1][t])) };
    out.target[mn][NAME[k]] = row;
    const f = a => a.map(x => x === null ? '  - ' : x.toFixed(2)).join(' ');
    console.log(`${mn.padEnd(6)} 答案${NAME[k]} 成${String(Math.round(row.succ * 100)).padStart(3)}% | 讀心器猜對自己線索的機率 第${TS.join('/')}步  1P ${f(row['1P'])}  2P ${f(row['2P'])}`);
  }
  // (3) 第 0 步換線索的差異，跟測試開局比
  const S0 = OH.clone(base); S0.pats = pats.map(p => p.slice());
  out.t0[mn] = {};
  for (const [i, lab] of [[0, '1P'], [1, '2P']]) {
    const f = flipStats(S0, i);
    const proj = Math.abs(dec[i][0].m.score(f.h[1]) - dec[i][0].m.score(f.h[0]));
    const all = t0stats.map(x => x.f[i]);
    const pct = (v, arr) => Math.round(100 * arr.filter(x => x < v).length / arr.length);
    const projAll = all.map(x => Math.abs(dec[i][0].m.score(x.h[1]) - dec[i][0].m.score(x.h[0])));
    out.t0[mn][lab] = { dist: +f.dist.toFixed(3), distPct: pct(f.dist, all.map(x => x.dist)), proj: +proj.toFixed(2), projPct: pct(proj, projAll), tv: +f.tv.toFixed(3), tvPct: pct(f.tv, all.map(x => x.tv)) };
    const q = out.t0[mn][lab];
    console.log(`   第0步換${lab}線索：記憶變化 ${q.dist}（一般開局的第 ${q.distPct} 百分位）讀心器方向差 ${q.proj}（第 ${q.projPct} 百分位）動作機率變化 ${q.tv}（第 ${q.tvPct} 百分位）`);
  }
}
const med = a => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
out.t0typical = [0, 1].map(i => ({ distMedian: +med(t0stats.map(x => x.f[i].dist)).toFixed(3), tvMedian: +med(t0stats.map(x => x.f[i].tv)).toFixed(3) }));
console.log('一般開局第0步換線索的中位數：1P 記憶變化', out.t0typical[0].distMedian, '動作變化', out.t0typical[0].tvMedian, '| 2P', out.t0typical[1].distMedian, out.t0typical[1].tvMedian);
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
