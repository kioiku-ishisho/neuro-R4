// 必敗開局逐步追蹤。同一地形、同一起點，比較幾種答案；每種答案重玩 reps 次，
// 各答案的第 r 次重玩用同一串動作亂數（hashU(5,000,000 + seed*1000 + r, t, i)），差異只來自線索。
// 每步每人記：位置、是否已站定、預期得分、五個動作機率（停上下左右）。
const OH = require('./core.js');
const fs = require('fs');
const [path, seedArg, answersArg, repsArg, outPath] = process.argv.slice(2);
const seed = +seedArg, reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const base = OH.reset(seed, P);
const out = { seed, pats: base.pats, starts: base.pos, runs: {} };
for (const a of answersArg.split(',')) {
  const k = NAME.indexOf(a);
  const runs = [];
  for (let r = 0; r < reps; r++) {
    let S = OH.clone(base); S.ans = [k >> 1, k & 1];
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    const st = [];
    while (!S.done) {
      const acts = [0, 0], rec = [];
      for (let i = 0; i < 2; i++) {
        const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
        h[i] = o.h;
        const pr = OH.softmax(o.logits);
        acts[i] = OH.pick(pr, OH.hashU(5000000 + seed * 1000 + r, S.t, i), false);
        rec.push({ pos: S.pos[i].slice(), lk: S.locked[i] ? 1 : 0, v: +o.value.toFixed(4), p: pr.map(x => +x.toFixed(4)), a: acts[i] });
      }
      st.push(rec);
      S = OH.step(S, acts, P);
    }
    runs.push({ o: S.outcome, lp: S.lockPat.slice(), st });
  }
  out.runs[a] = runs;
  const c = { 1: 0, 2: 0, 3: 0 }; runs.forEach(x => c[x.o]++);
  console.log(a, JSON.stringify(c));
}
fs.writeFileSync(outPath, JSON.stringify(out));
