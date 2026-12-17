// 救回的地圖換答案驗證：shift.js 裡原答案成功率 ≥ 門檻的地圖（只移一格），4 種答案各重玩 reps 次。
// 判讀：答案 k 與 3-k 是同一對格子。若只有原答案那一對成功、另一對失敗 → AI 改選了剛好正確的那一對（不看線索）；
// 若兩對都成功 → AI 在這張地圖上有用線索。原地圖也一起跑當對照。動作亂數與 compare.js、shift.js 相同。
// 用法：node shift_ans.js 模型.json data/shift.json 1651 0.6 200 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, shiftPath, seedArg, thrArg, repsArg, outPath] = process.argv.slice(2);
const seed = +seedArg, thr = +thrArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const SH = JSON.parse(fs.readFileSync(shiftPath, 'utf8'))[seed];
const base = OH.reset(seed, P);

function run(pats, k) {
  const c = { 1: 0, 2: 0, 3: 0 }, combos = {};
  for (let r = 0; r < reps; r++) {
    let S = OH.clone(base); S.pats = pats.map(p => p.slice()); S.ans = [k >> 1, k & 1];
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
    const key = S.lockPat.map(x => x < 0 ? '沒站' : NAME[x]).join('+');
    combos[key] = (combos[key] || 0) + 1;
  }
  return { succ: c[1] / reps, wrong: c[2] / reps, to: c[3] / reps,
    combos: Object.entries(combos).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([a, v]) => [a, v / reps]) };
}

const maps = [{ label: '原地圖', pats: base.pats }];
for (const m of SH.moves) if (m.succ >= thr) {
  const k = NAME.indexOf(m.cell); const pats = base.pats.map(p => p.slice()); pats[k] = m.dest;
  maps.push({ label: `${m.cell}${m.dir}(${m.dest})`, pats });
}
const kTrue = OH.ansK(base);
const out = { seed, trueAns: NAME[kTrue], maps: [] };
for (const m of maps) {
  const byAns = {}; for (let k = 0; k < 4; k++) byAns[NAME[k]] = run(m.pats, k);
  const pairOf = k => (byAns[NAME[k]].succ + byAns[NAME[3 - k]].succ) / 2;
  const rec = { label: m.label, byAns, truePair: pairOf(kTrue), otherPair: pairOf(kTrue === 0 || kTrue === 3 ? 1 : 0) };
  out.maps.push(rec);
  const pc = x => Math.round(x * 100) + '%';
  console.log(`${seed} ${m.label.padEnd(14)} 原答案那對 ${pc(rec.truePair)} 另一對 ${pc(rec.otherPair)} | ` +
    NAME.map(a => `${a}${pc(byAns[a].succ)}(${byAns[a].combos[0][0]})`).join(' '));
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
