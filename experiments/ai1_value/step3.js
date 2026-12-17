// 第 3 步：每局一筆。y = 成功(1)/否(0)。地形特徵（整局共用）：同色兩格距離、同形兩格距離、可能答案配對距離、最近兩格距離。
// 起始預期得分：1P、2P 第 0 步預期得分的平均。邏輯斯迴歸 + AUC；比較「只用地形」「只用起始預期得分」「兩者一起」。
const A=require('./data/t0feat2.json');const by={};A.forEach(r=>{(by[r.seed]=by[r.seed]||[]).push(r)});
const G=Object.values(by).map(v=>({seed:v[0].seed,y:v[0].outcome===1?1:0,o:v[0].outcome,scol:v[0].scol,sshp:v[0].sshp,comp:v[0].comp,minpair:v[0].minpair,v0:(v[0].v0+v[1].v0)/2,v1:v[0].v0,v2:v[1].v0}));
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
function solve(A,b){const n=b.length;const M=A.map((r,i)=>[...r,b[i]]);for(let c=0;c<n;c++){let m=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[m][c]))m=r;[M[c],M[m]]=[M[m],M[c]];for(let r=0;r<n;r++)if(r!==c){const f=M[r][c]/M[c][c];for(let k=c;k<=n;k++)M[r][k]-=f*M[c][k]}}return M.map((r,i)=>r[n]/r[i])}
function logit(X,y){const p=X[0].length;let b=new Array(p).fill(0);for(let it=0;it<50;it++){const H=Array.from({length:p},()=>new Array(p).fill(0)),g=new Array(p).fill(0);for(let i=0;i<X.length;i++){const z=X[i].reduce((s,v,j)=>s+v*b[j],0),pi=1/(1+Math.exp(-z)),w=pi*(1-pi);for(let a=0;a<p;a++){g[a]+=(y[i]-pi)*X[i][a];for(let c=0;c<p;c++)H[a][c]+=w*X[i][a]*X[i][c]}}const d=solve(H,g);b=b.map((v,j)=>v+d[j]);if(Math.max(...d.map(Math.abs))<1e-9)break}
let ll=0;const ph=X.map(x=>1/(1+Math.exp(-x.reduce((s,v,j)=>s+v*b[j],0))));ph.forEach((pi,i)=>ll+=y[i]?Math.log(pi):Math.log(1-pi));return{b,ll,ph}}
function auc(s,y){const P=[],N=[];s.forEach((v,i)=>(y[i]?P:N).push(v));let c=0;for(const p of P)for(const n of N)c+=p>n?1:p===n?0.5:0;return c/(P.length*N.length)}
const z=k=>{const v=G.map(g=>g[k]),m=mean(v),s=Math.sqrt(mean(v.map(x=>(x-m)**2)));G.forEach(g=>g['z_'+k]=(g[k]-m)/s)};['scol','sshp','comp','minpair','v0'].forEach(z);
const y=G.map(g=>g.y);
const L=['z_scol','z_sshp','z_comp','z_minpair'];
const fit=(ks)=>{const r=logit(G.map(g=>[1,...ks.map(k=>g[k])]),y);return{...r,auc:auc(r.ph,y)}};
const f0=fit([]),fL=fit(L),fV=fit(['z_v0']),fLV=fit([...L,'z_v0']);
const res={n:G.length,base:mean(y),
 layout:{auc:fL.auc,coef:Object.fromEntries(L.map((k,i)=>[k,fL.b[i+1]])),LR_vs_null:2*(fL.ll-f0.ll)},
 v0:{auc:fV.auc,coef:fV.b[1],LR_vs_null:2*(fV.ll-f0.ll)},
 both:{auc:fLV.auc,coef:Object.fromEntries([...L,'z_v0'].map((k,i)=>[k,fLV.b[i+1]])),LR_add_v0:2*(fLV.ll-fL.ll),LR_add_layout:2*(fLV.ll-fV.ll)}};
// 分箱：成功率 vs 地形（同色+同形距離和，五等分）與 vs 起始預期得分（五等分）
const qbin=(k,nb)=>{const s=[...G].sort((a,b)=>a[k]-b[k]);const out=[];for(let i=0;i<nb;i++){const g=s.slice(Math.floor(i*s.length/nb),Math.floor((i+1)*s.length/nb));out.push({lo:g[0][k],hi:g[g.length-1][k],n:g.length,succ:mean(g.map(x=>x.y)),wrong:mean(g.map(x=>x.o===2?1:0)),to:mean(g.map(x=>x.o===3?1:0))})}return out};
G.forEach(g=>g.spread=g.scol+g.sshp);
res.bin_spread=qbin('spread',5);res.bin_v0=qbin('v0',5);
const mp={};G.forEach(g=>{(mp[g.minpair]=mp[g.minpair]||[]).push(g)});res.bin_minpair=Object.entries(mp).map(([k,g])=>({minpair:+k,n:g.length,succ:mean(g.map(x=>x.y)),wrong:mean(g.map(x=>x.o===2?1:0))}));
// 地形固定後，起始預期得分還能分辨嗎：在 spread 五等分內，各自把 v0 切高低兩半比成功率
const s=[...G].sort((a,b)=>a.spread-b.spread);res.within=[];for(let i=0;i<5;i++){const g=s.slice(i*400,(i+1)*400).sort((a,b)=>a.v0-b.v0);res.within.push({lowV0:mean(g.slice(0,200).map(x=>x.y)),highV0:mean(g.slice(200).map(x=>x.y))})}
// 1P、2P 各自的起始預期得分
res.auc_v1=auc(G.map(g=>g.v1),y);res.auc_v2=auc(G.map(g=>g.v2),y);
require('fs').writeFileSync('data/step3.json',JSON.stringify(res,null,1));
console.log(JSON.stringify(res,null,1));
