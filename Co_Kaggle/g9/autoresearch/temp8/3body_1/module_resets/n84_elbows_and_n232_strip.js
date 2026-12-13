/*
Source-free n84 elbow and n232 rational failure controls.

n84 at W=4+8d, d=1/sqrt(2). T7 NW,T6 SE and T3 SW/NE, shifted 8x3
45-degree panel. Two actual conflicts of opposed wall tips; delete
both NW tips, or both opposing T3 tips, to obtain separate exact83.
S13 n83 narrower, so no score. Holding 59 upright and trying only
45-degree fill has |U|<=4-(1-d) with side V range spread <3; straight
marker bins cap24. This is not a bound for mixed-angles or changed host.

Separate n84 at W9.64: if three intact 3x3 diamond solids and 57
uprights, generic 9x9 marker phases require each solid consume exactly
eight. For R=3d, each of x+y and x-y covers at least four integer
levels; to obtain eight both must cover four, with even/odd matching.
All generic phases restrict each solid center to midpoint phase + an
integer/half (or half/integer) label center + errors |alpha|+|beta|
<=epsilon=.64-(R-1.5). Its eight labels span 3+4 row/col or 4+3.
Nominal centers of disjoint solids have integer L1 separation ≥5.
If two share a row, their labels leave an intervening upright run.
Facing adjacent upright labels have L1 distance 2.5 from the
nominal solid centers. Axial SAT doesn't suffice there, so their
center distances must reach R+1, within ≤2epsilon of the attainable
outward offset extremes. Left solid forces its adjacent host offset
>=.64−2epsilon and right solid forces facing host offset≤2epsilon.
This is a forbidden decrease along the occupied row. Same in columns.
Thus 21 distinct ranks needed vs18. Clipped solids, other bearings and
other host inventories are outside the claim.

n232 exact straight control at W13+4d (15.828427), T12/T12 transverse
and T3/T3 ends, 16 4-diamond packets. Verified count but loses S13.
Proposed rational c=.8,s=.6 shear W15.8, q-pitch10/7, does NOT fit:
packet v half-span is 2.9, not 2.8. In stated first packet j=-1.5,
exact SAT fails vs NW tip LL(0,W-12). For any phase, seven consecutive
q-pitches cover all seven residues mod 2; nearest packet to a common
NW/SE tip is <=1/7 in q while overlap forbids |q-qtip|<.4. Reversing
handedness doesn't fix the forbidden interval at these tip pairs.
Do not treat as narrower exact 232 or infer a global n266 bound.
*/
function exactN84Elbows(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[384,384],O=hf(S),out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,3],[1,1,3],[0,1,7],[1,0,6]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   if(n===7&&(i===6||j===6))continue;
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-3.5;i<=3.5;i++)for(let j=-1;j<=1;j++){let t=[96*i,0],v=[96*j,-24];p.push([add(O,mulD(sub(t,v))),add(O,mulD(add(t,v))),1]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN84Elbows(),null,2));

function exactN84ElbowsAlt(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[384,384],O=hf(S),out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,3],[1,1,3],[0,1,7],[1,0,6]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   if(n===3&&((ex===0&&i===0&&j===2)||(ex===1&&i===2&&j===0)))continue;
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-3.5;i<=3.5;i++)for(let j=-1;j<=1;j++){let t=[96*i,0],v=[96*j,-24];p.push([add(O,mulD(sub(t,v))),add(O,mulD(add(t,v))),1]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN84ElbowsAlt(),null,2));

function exactN232Rigid(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[1248,192],out=[],d=[0,48];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,3],[1,1,3],[0,1,12],[1,0,12]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-7.5;i<=7.5;i++)for(let j=-1.5;j<=1.5;j++){let q=add(S,m(d,2*i)),v=m(d,2*j);p.push([hf(add(q,v)),hf(sub(q,v)),1]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN232Rigid(),null,2));
