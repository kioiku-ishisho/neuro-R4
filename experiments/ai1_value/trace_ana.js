const T=require('./data/trace1651.json');const NAME=['紅圓','紅方','藍圓','藍方'];const pats=T.pats;
const DXY=[[0,0],[0,-1],[0,1],[-1,0],[1,0]];const man=(a,b)=>Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);
const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
const toward=(pos,p,k)=>{let s=0;for(let a=1;a<5;a++){const q=[pos[0]+DXY[a][0],pos[1]+DXY[a][1]];if(q[0]<0||q[1]<0||q[0]>9||q[1]>9)continue;if(man(q,pats[k])<man(pos,pats[k]))s+=p[a]}return s};
const out={};
console.log('t0 probs (停上下左右) and value:');
for(const a in T.runs){const s=T.runs[a][0].st[0];console.log(' ',a,'1P',JSON.stringify(s[0].p),s[0].v,'| 2P',JSON.stringify(s[1].p),s[1].v)}
for(const a in T.runs){const R=T.runs[a];out[a]={v:[[],[]],tw:[[[],[],[],[]],[[],[],[],[]]],stop:[[],[]],dist:[[[],[],[],[]],[[],[],[],[]]],n:[]};
for(let t=0;t<50;t++){const live=R.filter(r=>r.st.length>t);out[a].n.push(live.length);if(live.length<20){for(let i=0;i<2;i++){out[a].v[i].push(null);out[a].stop[i].push(null);for(let k=0;k<4;k++){out[a].tw[i][k].push(null);out[a].dist[i][k].push(null)}}continue}
for(let i=0;i<2;i++){out[a].v[i].push(+mean(live.map(r=>r.st[t][i].v)).toFixed(3));const un=live.filter(r=>!r.st[t][i].lk);
out[a].stop[i].push(un.length>=20?+mean(un.map(r=>r.st[t][i].p[0])).toFixed(3):null);
for(let k=0;k<4;k++){out[a].tw[i][k].push(un.length>=20?+mean(un.map(r=>toward(r.st[t][i].pos,r.st[t][i].p,k))).toFixed(3):null);out[a].dist[i][k].push(+mean(live.map(r=>man(r.st[t][i].pos,pats[k]))).toFixed(2))}}}}
// divergence between 藍方 and 紅方 (same RNG): fraction of replays where player position identical at step t
const A=T.runs['藍方'],B=T.runs['紅方'];const same=[[],[]];
for(let t=0;t<50;t++){for(let i=0;i<2;i++){let n=0,s=0;for(let r=0;r<A.length;r++){if(A[r].st.length>t&&B[r].st.length>t){n++;const p=A[r].st[t][i].pos,q=B[r].st[t][i].pos;if(p[0]===q[0]&&p[1]===q[1])s++}}same[i].push(n>=20?+(s/n).toFixed(3):null)}}
out.same=same;
console.log('same position 藍方 vs 紅方, 1P:',same[0].filter((x,i)=>i%5===0).join(' '),'\n  2P:',same[1].filter((x,i)=>i%5===0).join(' '));
for(const a of ['藍方','紅方']){console.log('==',a);for(const t of [0,1,3,5,10,15,20,25,30]){console.log(' t'+t,'v',out[a].v[0][t],out[a].v[1][t],'| 1P toward',out[a].tw[0].map(x=>x[t]).join('/'),'stop',out[a].stop[0][t],'| 2P toward',out[a].tw[1].map(x=>x[t]).join('/'),'stop',out[a].stop[1][t],'| dist1P',out[a].dist[0].map(x=>x[t]).join('/'),'dist2P',out[a].dist[1].map(x=>x[t]).join('/'))}}
// lock positions & times
for(const a in T.runs){const R=T.runs[a];const lt=[[],[]];const lp=[{},{}];R.forEach(r=>{for(let i=0;i<2;i++){const t=r.st.findIndex(s=>s[i].lk);if(t>=0){lt[i].push(t);const k=r.lp[i];lp[i][NAME[k]]=(lp[i][NAME[k]]||0)+1}}});console.log(a,'1P locks',JSON.stringify(lp[0]),'median t',lt[0].sort((x,y)=>x-y)[lt[0].length>>1],'| 2P locks',JSON.stringify(lp[1]),'median t',lt[1].sort((x,y)=>x-y)[lt[1].length>>1])}
require('fs').writeFileSync('data/trace_ana.json',JSON.stringify(out));
