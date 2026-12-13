/*
Scalar-only near-grid floor and guarded border prioritization; no pose inputs.
Run: node near_grid_floor.mjs [path to pinned S13 scalar CSV].
Preserve evidence tiers, not all imported as constraints:
- Three short: https://evand.github.io/square-packing/k2m3/ reports a
  no-hypothesis kernel-checked proof k>=6, with separate known k=3..5
  or two-short k=2 results. We checked source status, did not rebuild
  the full Lean corpus. Apply as hard floor k when n>=k^2-3.
- Four short: https://evand.github.io/square-packing/k2m4/ reports
  unrefereed exact/independently checked evidence, not the same kernel
  status for all cases. Sensitivity tier, not universal policy.
- Five short: https://squaremath.org/result/t-298.html is reported
  V0/C1, partial diagnostic replay and major reviews unresolved.
  Sensitivity only, not a basis for a universal veto.

Area and weak nonsquare rectangle floors are used in each scalar
screen. For the latter's primary discussion see arXiv:2609.37410.
Root width candidates obey an allowed raw cap, area/integer floor,
and exact integer crossings (where the border seat count jumps).
Propagate ordinary one-unit borders, floor(W)+floor(W+1) new units,
and downcount. Multiply candidate side by 1.0000001 only for pricing;
a true layout must independently pass parsers and verifier. Max per
destination, never sum competing layouts. A vector may mix widths
optimistically; for the reported winning triples there is no such
conflict. This is a prioritization proxy, not a geometric proof of
sufficiency or a bound on arbitrary construction families.

n523 at W22.985 survives all three near-grid screens, but no verified
layout or credible physical precursor. Needs ceil((523-22*22.985)/
(3-2sqrt(2)))=102 tilts by generic chord payments. Forecast .045631
after dropping the largest destination only if enough ordinary borders
and actual geometry work. Do not start a blind fit or quote as score.
*/
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
function screen(csv) {
const S=csv.trim().split(/\r?\n/).slice(1).map(l=>+l.split(',')[1]);S.unshift(NaN);
const E=1.0000001,N=S.length-1,goal=22.077132078057012-22.04;
function floor(n,tier){const k=Math.ceil(Math.sqrt(n)),d=k*k-n;let r=Math.sqrt(n);
 if(n>=8&&d)r=Math.max(r,.5+Math.sqrt(n-Math.floor(Math.sqrt(n))+.25));
 if((k>=3&&d<=3)||(k===2&&d<=2)||(tier>=4&&k>=5&&d<=4)||(tier>=5&&k>=7&&d<=5))r=Math.max(r,k);
 return r;
}
function vector(n,w,depth){let m=new Float64Array(N+1);for(let b=0;b<=depth&&w<S[N]+1e-12;b++){
  for(let j=Math.min(n,N);j>0;j--){let g=(S[j]-E*w)/Math.sqrt(j);if(g<=0)break;if(g>m[j])m[j]=g;}
  if(n>=N)break;n+=Math.floor(w)+Math.floor(w+1);w++;
 }return m;}
function roots(tier,cap,depth){let r=[];for(let n=1;n<=N;n++){
 const f=Math.max(floor(n,tier),S[n]-cap);
 if(f+1e-13>S[n])continue;
 const ws=[f];for(let w=Math.ceil(f);w<S[n]-1e-13;w++)if(w>f+1e-13)ws.push(w);
 const g=vector(n,ws[0],depth);for(let w of ws.slice(1)){const h=vector(n,w,depth);for(let j=1;j<=N;j++)g[j]=Math.max(h[j],g[j]);}
 let total=0,sp=[];for(let j=1;j<=N;j++)if(g[j]){total+=g[j];sp.push([j,g[j]]);}
 if(total>0)r.push({n,total,g,sp,ws});
 }return r.sort((a,b)=>b.total-a.total);}
function triple(r){
 let best=0,bestF=0,ids=[],idsF=[],leaves=0;
 for(let a=0;a+2<r.length;a++){
  if(r[a].total+r[a+1].total+r[a+2].total<= Math.min(best,bestF))break;
  for(let b=a+1;b+1<r.length;b++){
   if(r[a].total+r[b].total+r[b+1].total<=Math.min(best,bestF))break;
   let ab=r[a].g.slice(),abTot=r[a].total,abMax=Math.max(...r[a].sp.map(x=>x[1]));for(let [n,g] of r[b].sp)if(g>ab[n]){abTot+=g-ab[n];ab[n]=g;abMax=Math.max(g,abMax);}
   for(let c=b+1;c<r.length;c++){
    if(abTot+r[c].total<=Math.min(best,bestF))break;
    let now=abTot,peak=abMax;for(let [n,g] of r[c].sp)if(g>ab[n]){now+=g-ab[n];peak=Math.max(g,peak);}
    leaves++;let p=[r[a].n,r[b].n,r[c].n];if(now>best){best=now;ids=p;}
    if(now-peak>bestF){bestF=now-peak;idsF=p;}
   }
  }
 }
 return {best,bestF,ids,idsF,leaves};
}
const sum=(r,n)=>r.slice(0,n).reduce((a,x)=>a+x.total,0);
const k3two=roots(3,.005,2),k3all=roots(3,.005,32),k3large=roots(3,.010,32);
const n523=Array.from({length:7},(_,i)=>{const a=Array.from(vector(523,22.985,[0,1,2,3,4,5,32][i]));let total=a.reduce((s,x)=>s+x,0);return {total,fallback:total-Math.max(...a),dests:a.filter(x=>x>0).length};});
return {goal,topFourTwoBorders:sum(k3two,4),topTwoDeep:sum(k3all,2),bestSingle:k3large[0]&&[k3large[0].n,k3large[0].total],triples:[3,4,5].map(t=>[t,triple(roots(t,.005,32))]),n523};}

const payload=readFileSync(process.argv[2]??new URL("../inputs/s13_scalar_spans_only.csv",import.meta.url));
if(createHash("sha256").update(payload).digest("hex")!=="241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72")throw Error("S13 scalar CSV digest");
console.log(JSON.stringify(screen(payload.toString("utf8")),null,2));
