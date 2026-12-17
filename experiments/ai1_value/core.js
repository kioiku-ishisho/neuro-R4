(function (root) {
  'use strict';
  const N = 10, VIEW = 3, MAXSTEP = 50, OBS_DIM = 619;
  const OUT_NONE = 0, OUT_SUCCESS = 1, OUT_WRONG = 2, OUT_TIMEOUT = 3;
  const DXY = [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]];   // 0 停、1 上、2 下、3 左、4 右
  const OBS = { SELF: 0, PARTNER: 100, PATS: 200, HINT: 600, REMAIN: 604, LOCKED: 605, COORD: 606 };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }
  // 同一局同一步同一人一定拿到同一個亂數：倒退再前進、重播同局號都會走出一樣的結果
  function hashU(seed, t, i) {
    let h = (Math.imul(seed >>> 0, 374761393) + Math.imul(t + 1, 668265263) + Math.imul(i + 7, 2246822519)) >>> 0;
    h = Math.imul(h ^ h >>> 13, 1274126177) >>> 0; h = (h ^ h >>> 16) >>> 0;
    return mulberry32(h)();
  }

  const cheb = (p, q) => Math.max(Math.abs(p[0] - q[0]), Math.abs(p[1] - q[1]));
  const eq = (p, q) => p[0] === q[0] && p[1] === q[1];
  const patAt = (pats, p) => pats.findIndex(q => eq(q, p));

  // 開局：四格不重複、答案均勻、A 在空格、B 在空格且與 A 的 Chebyshev 距離 ≥ min_start_dist（分布同 env.reset；亂數源不同）
  function reset(seed, P) {
    const rand = mulberry32(seed);
    const cells = [];
    while (cells.length < 4) { const c = Math.floor(rand() * N * N); if (!cells.includes(c)) cells.push(c); }
    const pats = cells.map(c => [c % N, Math.floor(c / N)]);
    const ans = [rand() < 0.5 ? 0 : 1, rand() < 0.5 ? 0 : 1];
    const free = []; for (let c = 0; c < N * N; c++) if (!cells.includes(c)) free.push([c % N, Math.floor(c / N)]);
    const A = free[Math.floor(rand() * free.length)];
    const okB = free.filter(q => cheb(q, A) >= P.min_start_dist);
    const B = okB[Math.floor(rand() * okB.length)];
    const solo = !!P.solo, sb = !!P.solo_b;
    return { pats, ans, pos: [A.slice(), B.slice()], stays: [0, 0],
      locked: [solo && sb, solo && !sb], lockPat: [-1, -1], t: 0, done: false, outcome: OUT_NONE };
  }

  const clone = S => ({ pats: S.pats, ans: S.ans, pos: S.pos.map(p => p.slice()), stays: S.stays.slice(),
    locked: S.locked.slice(), lockPat: S.lockPat.slice(), t: S.t, done: S.done, outcome: S.outcome });
  const ansK = S => S.ans[0] * 2 + S.ans[1];
  function isCorrectPair(ans, i, j) {
    const k = ans[0] * 2 + ans[1];
    return i >= 0 && j >= 0 && i + j === 3 && (i === k || i === 3 - k);
  }

  // 一步（env.step）：兩人同時決定、一起結算；搶同格或互換＝兩人都留原地；走進對方所在而對方沒離開＝走的人留原地（先算 0 再算 1）
  function step(S0, acts, P) {
    if (S0.done) return clone(S0);
    const S = clone(S0);
    const eff = acts.map((a, i) => S0.locked[i] ? 0 : a);
    const cur = S0.pos;
    const tgt = eff.map((a, i) => {
      const x = cur[i][0] + DXY[a][0], y = cur[i][1] + DXY[a][1];
      return (x < 0 || y < 0 || x >= N || y >= N) ? cur[i].slice() : [x, y];
    });
    const clash = eq(tgt[0], tgt[1]) || (eq(tgt[0], cur[1]) && eq(tgt[1], cur[0]));
    let fin = clash ? cur.map(c => c.slice()) : tgt.map(t => t.slice());
    const c0 = !clash && eq(tgt[0], cur[1]) && eq(fin[1], cur[1]);
    const fin0 = c0 ? cur[0].slice() : fin[0];
    const c1 = !clash && eq(tgt[1], cur[0]) && eq(fin0, cur[0]);
    const fin1 = c1 ? cur[1].slice() : fin[1];
    fin = [fin0, fin1];
    const kk = ansK(S0);
    for (let i = 0; i < 2; i++) {
      const onPat = patAt(S0.pats, fin[i]);
      let st = (eff[i] === 0 && onPat >= 0) ? S0.stays[i] + 1 : 0;   // 只有「停」算（D17）
      let can = st >= 1 && S0.t >= P.min_lock_step;
      if (i === 0) can = can && (!P.a_waits_b || S0.locked[1]);
      const nl = !S0.locked[i] && can;
      if (nl) { S.locked[i] = true; S.lockPat[i] = onPat; }
      S.pos[i] = S0.locked[i] ? cur[i].slice() : fin[i];
      S.stays[i] = S0.locked[i] ? S0.stays[i] : st;
    }
    S.t = S0.t + 1;
    const both = S.locked[0] && S.locked[1];
    const lpSolo = P.solo_b ? S.lockPat[1] : S.lockPat[0];
    const soloOk = P.solo_pair ? (lpSolo === kk || lpSolo === 3 - kk) : lpSolo === kk;
    const correct = P.solo ? soloOk : isCorrectPair(S0.ans, S.lockPat[0], S.lockPat[1]);
    const timeout = !both && S.t >= MAXSTEP;
    S.done = both || timeout;
    S.outcome = both ? (correct ? OUT_SUCCESS : OUT_WRONG) : (timeout ? OUT_TIMEOUT : OUT_NONE);
    return S;
  }

  const visible = (S, i, P) => !!P.full_view || cheb(S.pos[i], S.pos[1 - i]) <= VIEW;
  // 此刻 i 拿到的線索：[顏色或 null, 形狀或 null]
  function hintOf(S, i, P) {
    const shown = S.t < P.hint_steps;
    return [shown && (i === 0 || P.both_hints) ? S.ans[0] : null, shown && (i === 1 || P.both_hints) ? S.ans[1] : null];
  }

  // 觀測（env.observe）：自己 100＋對方 100（看得到才有）＋四圖案 400＋線索 4＋剩餘步數＋自己是否站定＋座標 13
  function observe(S, i, P, useCoords = true) {
    const o = new Float32Array(OBS_DIM);
    const me = S.pos[i], ot = S.pos[1 - i], vis = visible(S, i, P);
    o[OBS.SELF + me[1] * N + me[0]] = 1;
    if (vis) o[OBS.PARTNER + ot[1] * N + ot[0]] = 1;
    S.pats.forEach((q, k) => { o[OBS.PATS + k * 100 + q[1] * N + q[0]] = 1; });
    const h = hintOf(S, i, P);
    if (h[0] !== null) o[OBS.HINT + h[0]] = 1;
    if (h[1] !== null) o[OBS.HINT + 2 + h[1]] = 1;
    o[OBS.REMAIN] = (MAXSTEP - S.t) / MAXSTEP;
    o[OBS.LOCKED] = S.locked[i] ? 1 : 0;
    if (useCoords) {
      const c = [me[0] / (N - 1), me[1] / (N - 1), vis ? ot[0] / (N - 1) : 0, vis ? ot[1] / (N - 1) : 0, vis ? 1 : 0];
      S.pats.forEach(q => c.push(q[0] / (N - 1), q[1] / (N - 1)));
      c.forEach((v, k) => { o[OBS.COORD + k] = v; });
    }
    return o;
  }

  // ---------- 網路 ----------
  function b64ToF32(s) {
    let bytes;
    if (typeof atob === 'function') { const bin = atob(s); bytes = new Uint8Array(bin.length); for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k); }
    else bytes = new Uint8Array(Buffer.from(s, 'base64'));
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  function loadNet(model) {
    const W = {};
    for (const [k, v] of Object.entries(model.weights)) W[k] = { a: b64ToF32(v.b64), shape: v.shape };
    return { W, H: model.hidden, useCoords: model.use_coords !== false };
  }
  // y = x @ W (+ b)；W 是 (in, out) 列優先
  function matvec(x, Wm, b) {
    const [nin, nout] = Wm.shape, A = Wm.a, y = new Float64Array(nout);
    if (b) for (let j = 0; j < nout; j++) y[j] = b.a[j];
    for (let i = 0; i < nin; i++) { const xi = x[i]; if (xi === 0) continue; const r = i * nout; for (let j = 0; j < nout; j++) y[j] += xi * A[r + j]; }
    return y;
  }
  const sig = v => 1 / (1 + Math.exp(-v));
  // 一步：回傳新的記憶 h、五個動作的分數、估分
  function forward(net, h, obs) {
    const W = net.W, H = net.H;
    let o = obs;
    if (!net.useCoords) { o = Float32Array.from(obs); o.fill(0, OBS.COORD); }
    const x = matvec(o, W.fc_w, W.fc_b); for (let j = 0; j < H; j++) x[j] = Math.max(0, x[j]);
    const ir = matvec(x, W.ir_w, W.ir_b), iz = matvec(x, W.iz_w, W.iz_b), inn = matvec(x, W.in_w, W.in_b);
    const hr = matvec(h, W.hr_w), hz = matvec(h, W.hz_w), hn = matvec(h, W.hn_w, W.hn_b);
    const h2 = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      const r = sig(ir[j] + hr[j]), z = sig(iz[j] + hz[j]), n = Math.tanh(inn[j] + r * hn[j]);
      h2[j] = (1 - z) * n + z * h[j];
    }
    const logits = Array.from(matvec(h2, W.pi_w, W.pi_b));
    const value = matvec(h2, W.v_w, W.v_b)[0];
    return { h: h2, logits, value };
  }
  function softmax(l) { const m = Math.max(...l), e = l.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
  function pick(probs, u, greedy) {
    if (greedy) { let b = 0; for (let k = 1; k < probs.length; k++) if (probs[k] > probs[b]) b = k; return b; }
    let c = 0; for (let k = 0; k < probs.length; k++) { c += probs[k]; if (u < c) return k; }
    return probs.length - 1;
  }

  const api = { N, VIEW, MAXSTEP, OBS_DIM, OBS, DXY, OUT_NONE, OUT_SUCCESS, OUT_WRONG, OUT_TIMEOUT,
    mulberry32, hashU, cheb, eq, patAt, reset, clone, step, observe, visible, hintOf, ansK, isCorrectPair,
    loadNet, forward, softmax, pick };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.OH = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
