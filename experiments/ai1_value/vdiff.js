// AI 1 × AI 1 原規則，開局與亂數同之前 2000 局（reset(seed)、hashU(seed,t,i)）。
// 每局每步記錄兩人的預期得分（含已站定的人，網路照樣在算）與兩人是否已站定，直到局結束。
const OH = require('./core.js');
const fs = require('fs');
const [path, nArg, outPath] = process.argv.slice(2);
const nGames = +nArg || 2000;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const games = [];
for (let seed = 1; seed <= nGames; seed++) {
  let S = OH.reset(seed, P);
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  const v1 = [], v2 = [], l1 = [], l2 = [];
  while (!S.done) {
    const acts = [0, 0], vals = [0, 0];
    for (let i = 0; i < 2; i++) {
      const out = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
      h[i] = out.h; vals[i] = out.value;
      acts[i] = OH.pick(OH.softmax(out.logits), OH.hashU(seed, S.t, i), false);
    }
    v1.push(+vals[0].toFixed(4)); v2.push(+vals[1].toFixed(4)); l1.push(S.locked[0] ? 1 : 0); l2.push(S.locked[1] ? 1 : 0);
    S = OH.step(S, acts, P);
  }
  games.push({ seed, o: S.outcome, v1, v2, l1, l2 });
}
fs.writeFileSync(outPath, JSON.stringify(games));
const oc = { 1: 0, 2: 0, 3: 0 }; games.forEach(g => oc[g.o]++);
console.log('games', games.length, JSON.stringify(oc));
