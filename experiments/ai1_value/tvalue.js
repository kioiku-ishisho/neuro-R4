// 「預期得分隨步數」圖的數字：依最後結果（成功／站錯／時間到）分組，每步預期得分的 10/25/50/75/90 百分位，
// 以及對全部資料點的一次擬合（截距 a、斜率 b、相關 r；圖上後來拿掉了擬合線，數字仍保留）。
// 讀 data/d2_normal.json（每人每步、還沒站定的步），輸出 data/t_value.json。只列該步至少 30 筆的點。
const fs = require('fs');
const R = JSON.parse(fs.readFileSync('data/d2_normal.json', 'utf8')); // [seed, t, player, cheb, vis, value, outcome, myPat, partnerPat, ansK]
const q = (a, p) => { const i = (a.length - 1) * p, l = Math.floor(i); return a[l] + (a[Math.ceil(i)] - a[l]) * (i - l); };
const out = {};
for (const oc of [1, 2, 3]) {
  const S = R.filter(r => r[6] === oc);
  let n = S.length, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (const r of S) { const x = r[1], y = r[5]; sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; }
  const b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n;
  const rr = (n * sxy - sx * sy) / Math.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy));
  const per = [];
  for (let t = 0; t < 50; t++) {
    const v = S.filter(r => r[1] === t).map(r => r[5]).sort((x, y) => x - y);
    if (v.length >= 30) per.push([t, v.length, ...[.1, .25, .5, .75, .9].map(p => +q(v, p).toFixed(3))]);
  }
  out[oc] = { games: new Set(S.map(r => r[0])).size, n, a: +a.toFixed(4), b: +b.toFixed(5), r: +rr.toFixed(3), per };
  console.log(oc, 'games', out[oc].games, 'rows', n);
}
fs.writeFileSync('data/t_value.json', JSON.stringify(out));
