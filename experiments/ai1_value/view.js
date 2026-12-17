// AI 1 × AI 1，三種「對方位置」輸入條件：
//   normal：原規則，7×7 視野內才輸入對方位置
//   full  ：全視野，永遠輸入對方位置（level_params.full_view = true）
//   none  ：永遠不輸入對方位置（清掉 100–199 對方格子、608–609 對方座標、610 看得到旗標）
// 遊戲規則（移動、碰撞、站定、計分）三組完全相同，只改網路的輸入。
// 三組用同一批開局（reset(seed)）與同一串亂數（hashU(seed,t,i)）。
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, outPath] = process.argv.slice(2);
const nGames = +nArg || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P0 = model.level_params;
const COND = {
  normal: { P: { ...P0 }, strip: false },
  full: { P: { ...P0, full_view: true }, strip: false },
  none: { P: { ...P0 }, strip: true },
};
function obsOf(S, i, c) {
  const o = OH.observe(S, i, c.P, net.useCoords);
  if (c.strip) { o.fill(0, OH.OBS.PARTNER, OH.OBS.PARTNER + 100); o[608] = 0; o[609] = 0; o[610] = 0; }
  return o;
}
const res = {};
for (const [name, c] of Object.entries(COND)) {
  const cnt = { 1: 0, 2: 0, 3: 0 }, visSteps = [0, 0], partnerOnes = [0, 0];
  for (let seed = 1; seed <= nGames; seed++) {
    let S = OH.reset(seed, c.P);
    const h = [new Float64Array(net.H), new Float64Array(net.H)];
    while (!S.done) {
      const acts = [0, 0];
      for (let i = 0; i < 2; i++) {
        const o = obsOf(S, i, c);
        visSteps[0] += o[610]; visSteps[1] += 1;
        let s = 0; for (let k = 100; k < 200; k++) s += o[k]; partnerOnes[0] += s; partnerOnes[1] += 1;
        const out = OH.forward(net, h[i], o);
        h[i] = out.h;
        acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(seed, S.t, i), false);
      }
      S = OH.step(S, acts, c.P);
    }
    cnt[S.outcome]++;
  }
  res[name] = { n: nGames, success: cnt[1], wrong: cnt[2], timeout: cnt[3],
    frac_steps_partner_visible: visSteps[0] / visSteps[1], frac_steps_partner_cell_on: partnerOnes[0] / partnerOnes[1] };
  console.log(name, JSON.stringify(res[name]));
}
fs.writeFileSync(outPath, JSON.stringify(res, null, 1));
