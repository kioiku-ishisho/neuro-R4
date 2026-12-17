const R=require('./data/t0feat.json');
const F=['cand_near','cand_far','cand_between','non_near','disp','correct_pair','wall','center','partner_dist'];
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const corr=(x,y)=>{const mx=mean(x),my=mean(y);let s=0,a=0,b=0;for(let i=0;i<x.length;i++){s+=(x[i]-mx)*(y[i]-my);a+=(x[i]-mx)**2;b+=(y[i]-my)**2}return s/Math.sqrt(a*b)};
function ols(X,y){const n=X.length,p=X[0].length;const A=Array.from({length:p},()=>new Array(p+1).fill(0));for(let i=0;i<n;i++)for(let a=0;a<p;a++){A[a][p]+=X[i][a]*y[i];for(let b=0;b<p;b++)A[a][b]+=X[i][a]*X[i][b]}
for(let c=0;c<p;c++){let m=c;for(let r=c+1;r<p;r++)if(Math.abs(A[r][c])>Math.abs(A[m][c]))m=r;[A[c],A[m]]=[A[m],A[c]];for(let r=0;r<p;r++)if(r!==c){const f=A[r][c]/A[c][c];for(let k=c;k<=p;k++)A[r][k]-=f*A[c][k]}}
const beta=A.map((r,i)=>r[p]/r[i]);const yh=X.map(x=>x.reduce((s,v,i)=>s+v*beta[i],0));const my=mean(y);const ss=y.reduce((s,v)=>s+(v-my)**2,0),se=y.reduce((s,v,i)=>s+(v-yh[i])**2,0);return {beta,R2:1-se/ss}}
const out={};
for(const pl of [0,1]){const S=R.filter(r=>r.player===pl);const y=S.map(r=>r.v0);
console.log('==',pl?'2P':'1P','n',S.length,'mean v0',mean(y).toFixed(3));
const cs={};for(const f of F){cs[f]=corr(S.map(r=>r[f]),y);}
console.log('corr with v0:',F.map(f=>f+' '+cs[f].toFixed(2)).join(' | '));
// standardized multiple regression
const z=f=>{const v=S.map(r=>r[f]),m=mean(v),s=Math.sqrt(mean(v.map(x=>(x-m)**2)));return v.map(x=>(x-m)/s)};
const Z=Object.fromEntries(F.map(f=>[f,z(f)]));const ym=mean(y),ys=Math.sqrt(mean(y.map(v=>(v-ym)**2)));
const fit=ols(S.map((_,i)=>[1,...F.map(f=>Z[f][i])]),y.map(v=>(v-ym)/ys));
console.log('std beta:',F.map((f,i)=>f+' '+fit.beta[i+1].toFixed(2)).join(' | '),' R2',fit.R2.toFixed(3));
for(const f of F){const g=F.filter(x=>x!==f);const r2=ols(S.map((_,i)=>[1,...g.map(x=>Z[x][i])]),y).R2;process.stdout.write(f+' dropR2 '+(fit.R2-r2).toFixed(3)+'  ')}console.log();
// only cand_near + cand_far
const f2=ols(S.map(r=>[1,r.cand_near,r.cand_far]),y);console.log('R2 with cand_near+cand_far only',f2.R2.toFixed(3));
// binned
const bins={};for(const f of ['cand_near','cand_far','cand_between']){bins[f]={};for(const r of S){const b=Math.min(r[f],14);(bins[f][b]=bins[f][b]||[]).push(r.v0)}console.log(f,Object.entries(bins[f]).filter(([b,v])=>v.length>=20).map(([b,v])=>b+':'+mean(v).toFixed(2)+'('+v.length+')').join(' '))}
out[pl]={cs,beta:fit.beta.slice(1),R2:fit.R2,bins:Object.fromEntries(Object.entries(bins).map(([f,o])=>[f,Object.entries(o).filter(([b,v])=>v.length>=20).map(([b,v])=>[+b,+mean(v).toFixed(3),v.length])]))};}
console.log('== feature means by outcome (both players pooled)');
for(const f of ['v0',...F]){console.log(f.padEnd(13),[1,2,3].map(o=>{const v=R.filter(r=>r.outcome===o).map(r=>r[f]);return mean(v).toFixed(2)}).join('  '))}
require('fs').writeFileSync('data/t0ana.json',JSON.stringify(out));
