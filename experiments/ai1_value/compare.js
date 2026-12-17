// 同地圖、換答案：比較必敗答案與穩贏答案下的移動模式。
// 每個開局 seed（地形、起點固定）× 4 種答案 × reps 次重玩；各答案的第 r 次重玩用同一串動作亂數
// hashU(5,000,000 + seed*1000 + r, t, i)（與 trace.js 相同），差異只來自線索。
// 1P 拿顏色線索、2P 拿形狀線索：同形狀的兩個答案只差 1P 的線索；同顏色的兩個答案只差 2P 的線索。
// 用法：node compare.js 模型.json 1651,1639,1211 200 輸出.json
const OH = require('./core.js');
const fs = require('fs');
const [path, seedsArg, repsArg, outPath] = process.argv.slice(2);
const reps = +repsArg;
const model = JSON.parse(fs.readFileSync(path, 'utf8'));
const net = OH.loadNet(model);
const P = model.level_params;
const NAME = ['紅圓', '紅方', '藍圓', '藍方'];
const VIEW = 3;
const near = (p, q) => OH.cheb(p, q) <= 1;                  // 圖案格的 3×3 內
const beside = (p, q) => OH.cheb(p, q) === 1;              // 圖案格的 8 鄰格
const med = a => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
const r3 = x => x === null ? null : +x.toFixed(3);

function play(base, k, actSeed) {
  let S = OH.clone(base); S.ans = [k >> 1, k & 1];
  const h = [new Float64Array(net.H), new Float64Array(net.H)];
  const pos = [[], []];
  while (!S.done) {
    const acts = [0, 0];
    for (let i = 0; i < 2; i++) {
      const o = OH.forward(net, h[i], OH.observe(S, i, P, net.useCoords));
      h[i] = o.h;
      acts[i] = OH.pick(OH.softmax(o.logits), OH.hashU(actSeed, S.t, i), false);
    }
    for (let i = 0; i < 2; i++) pos[i].push({ p: S.pos[i].slice(), lk: S.locked[i], a: S.locked[i] ? -1 : acts[i] });
    S = OH.step(S, acts, P);
  }
  for (let i = 0; i < 2; i++) pos[i].push({ p: S.pos[i].slice(), lk: S.locked[i], a: -1 });
  return { o: S.outcome, lp: S.lockPat.slice(), pos };
}

function gameStats(g, pats) {
  const T = g.pos[0].length - 1;
  const s = { o: g.o };
  // 第一次看到對方（Chebyshev ≤ 3）
  s.see = -1;
  for (let t = 0; t <= T; t++) if (OH.cheb(g.pos[0][t].p, g.pos[1][t].p) <= VIEW) { s.see = t; break; }
  s.pl = [0, 1].map(i => {
    const P_ = g.pos[i];
    const lockT = P_.findIndex(x => x.lk);
    // 第一個走進 3×3 的圖案格（同步進兩格取編號小的）
    let first = -1, firstT = -1;
    for (let t = 0; t <= T && first < 0; t++) for (let k = 0; k < 4; k++) if (near(P_[t].p, pats[k])) { first = k; firstT = t; break; }
    // 每格 3×3 內待過的步數（還沒站定）、在旁邊按停的次數
    const dwell = [0, 0, 0, 0], stopBeside = [0, 0, 0, 0];
    for (let t = 0; t < T; t++) {
      if (P_[t].lk) continue;
      for (let k = 0; k < 4; k++) {
        if (near(P_[t].p, pats[k])) dwell[k]++;
        if (P_[t].a === 0 && beside(P_[t].p, pats[k]) && OH.patAt(pats, P_[t].p) < 0) stopBeside[k]++;
      }
    }
    return { lockT, lockPat: g.lp[i], first, firstT, dwell, stopBeside };
  });
  const [a, b] = s.pl.map(x => x.lockT);
  s.firstLocker = a < 0 && b < 0 ? 'none' : b < 0 || (a >= 0 && a < b) ? '1P' : a < 0 || b < a ? '2P' : 'same';
  s.gap = a >= 0 && b >= 0 ? Math.abs(a - b) : null;
  return s;
}

// 兩組重玩（同亂數）第 t 步位置相同的比例
function samePos(A, B, i, ts) {
  return ts.map(t => {
    let n = 0, s = 0;
    for (let r = 0; r < A.length; r++) {
      const x = A[r].pos[i], y = B[r].pos[i];
      const px = x[Math.min(t, x.length - 1)].p, py = y[Math.min(t, y.length - 1)].p;   // 遊戲結束後停在最後位置
      n++; if (px[0] === py[0] && px[1] === py[1]) s++;
    }
    return r3(s / n);
  });
}

const out = {};
const TS = [1, 3, 5, 10, 15, 20, 30, 40];
for (const seed of seedsArg.split(',').map(Number)) {
  const base = OH.reset(seed, P);
  const runs = {};
  for (let k = 0; k < 4; k++) {
    runs[NAME[k]] = [];
    for (let r = 0; r < reps; r++) runs[NAME[k]].push(play(base, k, 5000000 + seed * 1000 + r));
  }
  const res = { pats: base.pats.map((p, k) => NAME[k] + '(' + p + ')'), starts: base.pos, trueAns: NAME[OH.ansK(base)], byAnswer: {}, samePos: {} };
  for (const ans of NAME) {
    const G = runs[ans].map(g => gameStats(g, base.pats));
    const n = G.length;
    const cnt = (f) => r3(G.filter(f).length / n);
    const pl = [0, 1].map(i => {
      const firstDist = {}, lockDist = {};
      G.forEach(g => { const x = g.pl[i]; const f = x.first < 0 ? '沒有' : NAME[x.first]; firstDist[f] = (firstDist[f] || 0) + 1;
        const l = x.lockPat < 0 ? '沒站' : NAME[x.lockPat]; lockDist[l] = (lockDist[l] || 0) + 1; });
      const norm = o => Object.fromEntries(Object.entries(o).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, r3(v / n)]));
      return {
        firstNear: norm(firstDist), firstNearT: med(G.filter(g => g.pl[i].firstT >= 0).map(g => g.pl[i].firstT)),
        lockAt: norm(lockDist), lockT: med(G.filter(g => g.pl[i].lockT >= 0).map(g => g.pl[i].lockT)),
        dwell: NAME.map((_, k) => r3(mean(G.map(g => g.pl[i].dwell[k])))),
        stopBeside: NAME.map((_, k) => r3(mean(G.map(g => g.pl[i].stopBeside[k])))),
        stopBesideTotal: r3(mean(G.map(g => g.pl[i].stopBeside.reduce((x, y) => x + y, 0)))),
      };
    });
    res.byAnswer[ans] = {
      succ: cnt(g => g.o === 1), wrong: cnt(g => g.o === 2), timeout: cnt(g => g.o === 3),
      seeEver: cnt(g => g.see >= 0), seeT: med(G.filter(g => g.see >= 0).map(g => g.see)),
      firstLocker: { '1P': cnt(g => g.firstLocker === '1P'), '2P': cnt(g => g.firstLocker === '2P'), same: cnt(g => g.firstLocker === 'same'), none: cnt(g => g.firstLocker === 'none') },
      lockGap: med(G.filter(g => g.gap !== null).map(g => g.gap)),
      players: { '1P': pl[0], '2P': pl[1] },
    };
  }
  // 只差 1P 線索（同形狀）：看 2P 的路徑變不變；只差 2P 線索（同顏色）：看 1P 的路徑變不變。
  // 對照：自己的線索也變了的那個人。
  const pairs = [['紅圓', '藍圓', '只差1P線索'], ['紅方', '藍方', '只差1P線索'], ['紅圓', '紅方', '只差2P線索'], ['藍圓', '藍方', '只差2P線索']];
  for (const [x, y, lab] of pairs) {
    res.samePos[x + '↔' + y] = { diff: lab, t: TS, '1P': samePos(runs[x], runs[y], 0, TS), '2P': samePos(runs[x], runs[y], 1, TS) };
  }
  out[seed] = res;
  console.log('seed', seed, Object.entries(res.byAnswer).map(([a, v]) => a + ' 成' + Math.round(v.succ * 100) + '%').join(' '));
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
