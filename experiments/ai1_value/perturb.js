// 當機原因：只改 AI 看到的輸入，不改真正的遊戲（圖案格實際位置、答案、站定與成敗都照原圖）。
// 條件：
//   線索：1P 看到相反的顏色、2P 看到相反的形狀、兩人都換。
//   假移一格：讓 AI 以為某一格移了一步（實際沒動），兩人都看到；四格 × 四方向（同 shift.js）。
//   關鍵移動再細分：整局只有 1P／2P 看到；只在第 0–2 步看到（之後看到原圖），兩人、只 1P、只 2P；只在第 0 步看到。
//   對照：真的移一格（同 shift.js）。
// 記：成功率、第 0/1/2/5 步兩人的平均預期得分。亂數同 compare/shift。
// 用法：node perturb.js 模型.json 1651 200 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, seedArg, repsArg, outPath] = process.argv.slice(2);
const seed = +seedArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model); const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const DIRS = [['上', 0, -1], ['下', 0, 1], ['左', -1, 0], ['右', 1, 0]];
const eq = (p, q) => p[0] === q[0] && p[1] === q[1];
const base = OH.reset(seed, P);
const TV = [0, 1, 2, 5];

// cond: { realPats, seenPats: [1P 看到的, 2P 看到的] 或 null, seenUntil, hintFlip: [bool, bool] }
function run(cond) {
  let succ = 0, wrong = 0, to = 0; const V = [TV.map(() => 0), TV.map(() => 0)]; const nV = TV.map(() => 0);
  for (let r = 0; r < reps; r++) {
    let S = OH.clone(base); S.pats = cond.realPats.map(p => p.slice());
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    while (!S.done) {
      const acts = [0, 0];
      for (let i = 0; i < 2; i++) {
        const V_ = OH.clone(S);
        if (cond.seenPats && cond.seenPats[i] && S.t <= (cond.seenUntil ?? 99)) V_.pats = cond.seenPats[i];
        if (cond.hintFlip && cond.hintFlip[i]) V_.ans = i === 0 ? [1 - S.ans[0], S.ans[1]] : [S.ans[0], 1 - S.ans[1]];
        const o = OH.forward(net, h[i], OH.observe(V_, i, P, net.useCoords)); h[i] = o.h;
        const ti = TV.indexOf(S.t); if (ti >= 0) { V[i][ti] += o.value; if (i === 1) nV[ti]++; }
        acts[i] = OH.pick(OH.softmax(o.logits), OH.hashU(5000000 + seed * 1000 + r, S.t, i), false);
      }
      S = OH.step(S, acts, P);
    }
    if (S.outcome === 1) succ++; else if (S.outcome === 2) wrong++; else to++;
  }
  return { succ: succ / reps, wrong: wrong / reps, to: to / reps, v1P: V[0].map((v, j) => +(v / nV[j]).toFixed(3)), v2P: V[1].map((v, j) => +(v / nV[j]).toFixed(3)) };
}
const rows = [];
const add = (group, label, cond) => { const r = run(cond); rows.push({ group, label, ...r });
  console.log(`${group.padEnd(8)} ${label.padEnd(16)} 成${String(Math.round(r.succ * 100)).padStart(3)}% 錯${String(Math.round(r.wrong * 100)).padStart(3)}% 時${String(Math.round(r.to * 100)).padStart(3)}% | 預期得分 第${TV.join('/')}步 1P ${r.v1P.map(x => x.toFixed(2)).join(' ')}  2P ${r.v2P.map(x => x.toFixed(2)).join(' ')}`); };
const B = base.pats;
add('原圖', '照原樣', { realPats: B });
add('線索', '1P看到相反顏色', { realPats: B, hintFlip: [true, false] });
add('線索', '2P看到相反形狀', { realPats: B, hintFlip: [false, true] });
add('線索', '兩人都換', { realPats: B, hintFlip: [true, true] });
const moves = [];
for (let k = 0; k < 4; k++) for (const [dn, dx, dy] of DIRS) {
  const q = [B[k][0] + dx, B[k][1] + dy];
  if (q[0] < 0 || q[1] < 0 || q[0] > 9 || q[1] > 9 || B.some(p => eq(p, q)) || base.pos.some(p => eq(p, q))) continue;
  const pats = B.map(p => p.slice()); pats[k] = q; moves.push({ label: `${NAME[k]}${dn}(${q})`, pats });
}
for (const m of moves) add('假移一格', m.label, { realPats: B, seenPats: [m.pats, m.pats] });
for (const m of moves) add('真移一格', m.label, { realPats: m.pats });
const key = moves.filter(m => /^藍方左|^紅圓下/.test(m.label));
for (const m of key) {
  add('細分', m.label + ' 只1P看到', { realPats: B, seenPats: [m.pats, null] });
  add('細分', m.label + ' 只2P看到', { realPats: B, seenPats: [null, m.pats] });
  add('細分', m.label + ' 只第0-2步', { realPats: B, seenPats: [m.pats, m.pats], seenUntil: 2 });
  add('細分', m.label + ' 只1P第0-2步', { realPats: B, seenPats: [m.pats, null], seenUntil: 2 });
  add('細分', m.label + ' 只2P第0-2步', { realPats: B, seenPats: [null, m.pats], seenUntil: 2 });
  add('細分', m.label + ' 只第0步', { realPats: B, seenPats: [m.pats, m.pats], seenUntil: 0 });
}
fs.writeFileSync(outPath, JSON.stringify({ seed, ans: NAME[OH.ansK(base)], TV, rows }, null, 1));
