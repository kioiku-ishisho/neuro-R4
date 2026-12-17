// 兩人預期得分差的每步摘要：讀 data/vdiff.json（vdiff.js 輸出），依結果分組。
// 每步一列：[t, 局數, |1P−2P| 的 25/50/75 百分位, (1P−2P) 的 25/50/75 百分位, (1P−2P) 平均]。只列至少 30 局的步。
// 輸出 data/vdiff_sum.json。
const fs = require('fs');
const G = JSON.parse(fs.readFileSync('data/vdiff.json', 'utf8'));
const q = (a, p) => { a = [...a].sort((x, y) => x - y); const i = (a.length - 1) * p, l = Math.floor(i); return a[l] + (a[Math.ceil(i)] - a[l]) * (i - l); };
const out = {};
for (const o of [1, 2, 3]) {
  const per = [];
  for (let t = 0; t < 50; t++) {
    const d = [];
    G.filter(g => g.o === o && g.v1.length > t).forEach(g => d.push(g.v1[t] - g.v2[t]));
    if (d.length < 30) continue;
    const a = d.map(Math.abs);
    per.push([t, d.length, ...[.25, .5, .75].map(p => +q(a, p).toFixed(3)), ...[.25, .5, .75].map(p => +q(d, p).toFixed(3)),
      +(d.reduce((x, y) => x + y) / d.length).toFixed(3)]);
  }
  out[o] = per;
}
fs.writeFileSync('data/vdiff_sum.json', JSON.stringify(out));
console.log(Object.entries(out).map(([k, v]) => k + ': ' + v.length + ' steps').join(', '));
