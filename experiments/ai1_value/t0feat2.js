// 在 data/t0feat.json 上補四個「整個地形」的特徵，輸出 data/t0feat2.json（step3.js、step4.js 讀這個）。
//   comp   ：兩組「可能答案配對」（紅圓–藍方、紅方–藍圓）距離的平均
//   scol   ：兩組「同色」（紅圓–紅方、藍圓–藍方）距離的平均
//   sshp   ：兩組「同形」（紅圓–藍圓、紅方–藍方）距離的平均
//   minpair：四格中最近兩格的距離
// 距離都是曼哈頓距離。用法：node t0feat2.js <模型檔>（只讀規則設定以重建開局）
const OH = require('./core.js');
const fs = require('fs');
const P = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')).level_params;
const R = JSON.parse(fs.readFileSync('data/t0feat.json', 'utf8'));
const man = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
for (const r of R) {
  const p = OH.reset(r.seed, P).pats;
  r.comp = (man(p[0], p[3]) + man(p[1], p[2])) / 2;
  r.scol = (man(p[0], p[1]) + man(p[2], p[3])) / 2;
  r.sshp = (man(p[0], p[2]) + man(p[1], p[3])) / 2;
  r.minpair = Math.min(...[[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]].map(([a, b]) => man(p[a], p[b])));
}
fs.writeFileSync('data/t0feat2.json', JSON.stringify(R));
console.log('rows', R.length);
