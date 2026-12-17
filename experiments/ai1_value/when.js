// 當機從第幾步開始：同一個開局，必敗地圖 vs 移一格救回的地圖，同答案、同一串亂數（與 compare/shift 相同）。
// 每次重玩記每步兩人的位置、動作機率、預期得分。比較：
// (1) 兩張地圖第一次出現位置不同的步數，以及是誰先不同；
// (2) 每步每人「往各圖案格走」的機率（會讓自己離那格更近的動作機率總和，用原地圖的格子位置；移動的那格用各自地圖的位置）；
// (3) 每步預期得分。
// 用法：node when.js 模型.json 1651 "藍方左:3:2,8;紅圓下:0:1,2" 200 輸出.json   （名稱:格子編號:新位置）
const OH = require('./core.js');
const fs = require('fs');
const [path, seedArg, movesArg, repsArg, outPath] = process.argv.slice(2);
const seed = +seedArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const DXY = [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]];
const man = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
const base = OH.reset(seed, P);
const maps = [{ name: '必敗原圖', pats: base.pats }];
for (const m of movesArg.split(';')) {
  const [name, k, xy] = m.split(':'); const pats = base.pats.map(p => p.slice()); pats[+k] = xy.split(',').map(Number);
  maps.push({ name, pats });
}
function play(pats, r) {
  let S = OH.clone(base); S.pats = pats.map(p => p.slice());
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  const st = [];
  while (!S.done) {
    const acts = [0, 0], rec = [];
    for (let i = 0; i < 2; i++) {
      const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords)); h[i] = o.h;
      const pr = OH.softmax(o.logits);
      acts[i] = OH.pick(pr, OH.hashU(5000000 + seed * 1000 + r, S.t, i), false);
      rec.push({ pos: S.pos[i].slice(), lk: S.locked[i], p: pr, v: o.value });
    }
    st.push(rec); S = OH.step(S, acts, P);
  }
  return { o: S.outcome, lp: S.lockPat.slice(), st };
}
const toward = (pos, p, q) => { let s = 0; for (let a = 1; a < 5; a++) { const n = [pos[0] + DXY[a][0], pos[1] + DXY[a][1]];
  if (n[0] < 0 || n[1] < 0 || n[0] > 9 || n[1] > 9) continue; if (man(n, q) < man(pos, q)) s += p[a]; } return s; };
const runs = maps.map(m => Array.from({ length: reps }, (_, r) => play(m.pats, r)));
const out = { seed, ans: NAME[OH.ansK(base)], maps: maps.map(m => ({ name: m.name, pats: m.pats })), perMap: [], diverge: {} };
const TS = [...Array(40).keys()];
maps.forEach((m, mi) => {
  const R = runs[mi]; const c = { 1: 0, 2: 0, 3: 0 }; R.forEach(x => c[x.o]++);
  const pl = [0, 1].map(i => ({
    tw: NAME.map((_, k) => TS.map(t => { const L = R.filter(x => x.st.length > t && !x.st[t][i].lk); return L.length >= 20 ? +(L.reduce((s, x) => s + toward(x.st[t][i].pos, x.st[t][i].p, m.pats[k]), 0) / L.length).toFixed(3) : null; })),
    v: TS.map(t => { const L = R.filter(x => x.st.length > t); return L.length >= 20 ? +(L.reduce((s, x) => s + x.st[t][i].v, 0) / L.length).toFixed(3) : null; }),
  }));
  out.perMap.push({ name: m.name, succ: c[1] / reps, wrong: c[2] / reps, to: c[3] / reps, players: pl });
});
// 兩張地圖第一次位置不同的步數
for (let mi = 1; mi < maps.length; mi++) {
  const first = [], who = { '1P': 0, '2P': 0, '同時': 0, '沒分開': 0 };
  for (let r = 0; r < reps; r++) {
    const A = runs[0][r].st, B = runs[mi][r].st; let d = -1;
    for (let t = 0; t < Math.min(A.length, B.length); t++) {
      const x = [0, 1].map(i => A[t][i].pos[0] !== B[t][i].pos[0] || A[t][i].pos[1] !== B[t][i].pos[1]);
      if (x[0] || x[1]) { d = t; who[x[0] && x[1] ? '同時' : x[0] ? '1P' : '2P']++; break; }
    }
    if (d < 0) who['沒分開']++; else first.push(d);
  }
  first.sort((a, b) => a - b);
  const hist = {}; first.forEach(t => hist[t] = (hist[t] || 0) + 1);
  out.diverge[maps[mi].name] = { median: first[first.length >> 1], q25: first[Math.floor(first.length / 4)], q75: first[Math.floor(first.length * 3 / 4)], who, hist };
}
fs.writeFileSync(outPath, JSON.stringify(out));
const pc = x => x === null ? '  - ' : String(Math.round(x * 100)).padStart(3) + '%';
for (const pm of out.perMap) {
  console.log(`\n== ${pm.name}：成${pc(pm.succ)} 錯${pc(pm.wrong)} 時${pc(pm.to)}`);
  for (const [i, lab] of [[0, '1P'], [1, '2P']]) {
    console.log(`  ${lab} 往各格走的機率  步: ${[0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30].map(t => String(t).padStart(4)).join(' ')}`);
    NAME.forEach((n, k) => console.log(`     ${n}            ${[0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30].map(t => pc(pm.players[i].tw[k][t])).join(' ')}`));
    console.log(`     預期得分        ${[0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30].map(t => (pm.players[i].v[t] === null ? '-' : pm.players[i].v[t].toFixed(2)).padStart(4)).join(' ')}`);
  }
}
for (const [k, v] of Object.entries(out.diverge)) console.log(`\n必敗原圖 vs ${k}：第一次位置不同 中位第 ${v.median} 步（25%–75%：${v.q25}–${v.q75}）誰先：${JSON.stringify(v.who)}\n  分布 ${JSON.stringify(v.hist)}`);
