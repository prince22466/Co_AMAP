/*
Source-free exact 198 and 199 at W0=12.5+3d, d=1/sqrt(2).
T12/T11 side steps held. Replacing two T2 ends plus x3 long D strip by
two almost-T3 ends and a shorter strip pays one more piece exactly.
At 199 still .00663049 wider than S13 for 199. No hard200.

Scoped terminal obstruction: any six units cannot be wholly in the
open terminal q=x+y<=4.021 with x,y>=0 and x<1 implies y<=2.627.
This proof does NOT exclude units straddling this triangle/core boundary.

Split LEFT (entire unit x<2) and RIGHT (reaches x>=2). For three LEFT
sorted by center height A,B,C, let Y=top of C, B halfspan z=(c+s)/2,
and eta the signed horizontal direction of an adjacent separating
normal with finite horizontal magnitude t relative to the vertical.
For each endpoint E, support Q_E on (±t,±1) obeys
Q_E+(1+t)z_E>=1+t by piecewise concavity across body angle, endpoints
at upright or normal alignment. Against B, each vertical charge is
>=1+Q_B-t*a, a<=|x_B-1|<=1-z, sharpened by epsilon_E=2-z_E-x_E on
right wall. If xB>=1 or xE<=1 the right-hand case cannot improve z;
left-hand case is its reflection. Candidate minimizing slopes are
zero and B's native slope in that sign chart. If either is zero,
Y>=3 from z+(1-z). Else both are toward the same far wall and their
nonzero slopes s/c,c/s give Y>=2+2/(1+c+s)+(s/c)*epsilon_A>=2sqrt(2).

For Y>=2sqrt(2), notch forces top vertex x0>=1. Let delta=Y-2.627
>.201. Its left edge slope must be tC=sC/cC<=1: otherwise either
it crosses x=1 within depth delta or its previous vertex crosses the
notch. Need x0>=1+delta*tC and delta<=min((1-cC)/tC,.394/(1+tC)).
First requires tC>.402 and gives <=.241 up to tC=.61; second then
<=.245. Thus Y<=2.873, xC>1. Both endpoints above point toward
right, B left. The previous native-angle bound yields epsilon_A<.065
(use p=s/c ranges 0,.38,.50,.60,.70,.80,1 in
2/(1+(1+p)/sqrt(1+p²))+.065p>.873). Also yA<=zA+.045 from the
available excess height. Any fourth LEFT would give two distinct
C centers with x in [1,1.37], y in [2.12,2.23], impossible.

For RIGHT use u=x-(2-d), t=y-.5. u,t>=0,
.207<=u+t<=1.522, u<=1.314. Diameter of t>.82 triangle <1. If three
t<=.82 sorted by u, adjacent gaps >=.572 and <=.742. Consecutive
|delta t|>.670, t3<=.378, so t2>t1,t3. From t1>=.207-u1,
u2>=u1+sqrt(1-(.82-max(0,.207-u1))²)>=.779 by endpoint concavity,
forcing u3>1.35. Thus three RIGHT require a center t>.82.

Such R with three LEFT clashes: when .82<=t<=.95, its incircle
hits A's inscribed axial square of halfwidth sigma=.25/zA, since
positive distance components bounded by
(.879-t+zA-sigma)_+ and (.5+t-zA-sigma)_+.
Their squared sum is convex in t; use at .82 zA bands [.5,.67],[.67,d],
and at .95 bands [.5,.65],[.65,.69],[.69,d]. Each upper sum <.25.
For t>=.95 it clashes with C's incircle: |dx| bounded by
.864-.201*tC-(cC-sC)/2 and |dy|<=1.423-zC; the squared sum <1 on
tC bands [.4,.6],[.6,.8],[.8,.9],[.9,1] taking appropriate component
endpoints. Thus no three LEFT and three RIGHT together: cap5 wholly
contained. The initial proposed proof of confinement for every return
was withdrawn after correcting side slit offsets, and is not included.
*/
function exactN200Precursor(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[1200,144],out=[],d=[0,48];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,2],[1,1,2],[0,1,12],[1,0,11]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-7.5;i<=7.5;i++)for(let j=-1;j<=1;j++){let q=add(S,m(d,2*i)),v=add([48,0],m(d,2*j));p.push([hf(add(q,v)),hf(sub(q,v)),1]);}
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
console.log(JSON.stringify(exactN200Precursor(),null,2));

function exactN199Matched(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[1200,144],out=[],d=[0,48];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,1,12],[1,0,11]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)if(i!==0||j!==2){let x=[i*96+48,0],y=[j*96+48,0];p.push([x,y,0],[sub(S,y),sub(S,x),0]);}
 for(let i=-7;i<=7;i++)for(let j=-1;j<=1;j++){let q=add(S,m(d,2*i)),v=add([48,0],m(d,2*j));p.push([hf(add(q,v)),hf(sub(q,v)),1]);}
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
console.log(JSON.stringify(exactN199Matched(),null,2));
