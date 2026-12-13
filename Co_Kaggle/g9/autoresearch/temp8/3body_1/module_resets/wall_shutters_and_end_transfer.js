/*
Source-free n105 wall shutter and n71 end transfer.

n105 W10.739, matching exact count 100 in two physically distinct layouts:
four T4 banks +60 clipped 8x8 diamonds; or same banks +40 diamonds and
20 upright replacements. Scoped new chamber holds at most six square
centers, so 80 held +4*6<=104. This is a fixed roof with four allocated
wall chambers, not a global cap.

For each half-wall use x>=0 with y from the wall. Retained D centers at
(d,H),(3d,H), d=1/sqrt(2), H=5.3695-4d, guarantee y<=H-d<1.834.
For x>=sqrt(2), retained U demands y>=1.5 and near D forces x+y<3.249,
x<1.749; x>=1.749 then y<1.481 by its bottom vertex. For y<=1.10,
near upright corner forces x<.88. Partition center set in each half
into three cliques (A takes all y<=1.10; x in [.03,.85],y<=1.155;
or x in [.065,.815],y<=1.257). Two A centers face a same-wall SAT bound
by tier max horizontal/height (.88,1.10),(.85,1.155),(.815,1.257).
Upright-normal endpoint excluded by (X-.5)^2+(Y-1)^2<.25; the alternative
normal-aligned endpoint excluded by the positive quartic in the verifier
(Bernstein subdivision of four equal quarters, only integer arithmetic).
Class B are remaining x<=.815: both y>1.257 give difference box
.815x.577; else one x<.065, use .67x.734 for small x-gap and the D bottom
roof y<=1.35 for larger x>.67. Class C are remaining x>.815: if x_max
<=sqrt(2), .600x.734; else y of the outer point is 1.5..3.249-x and
convex endpoint bounds relative to lower x/y tiers (.815,1.155)
or (.85,1.10) give distance <1. Hence at most 3 per half, 6 per chamber.

n71: W0=7.5+sqrt(2). Exact 69 with two complete diagonal lanes and
T7/T6 banks. Shortening both returns drops three D but admits four
actual upright end pockets, exact 70. Still loses S13 n70 scalar.
Hold 66 (49 bank squares and 17 D in the trimmed lanes). From W0 to
8.927 with lanes recentered, h=W-8 and delta=W-W0, in q=X+Y,v=X-Y
the common lane span leaves gaps <=1+delta<sqrt(2), so any free center
must lie in one end. End pocket normal cut chords at x=2+h,y=1+h have
only a delta-wide slit after bank or lane occupancy. Own support
makes normal penetration at most delta/2, so every free unit of that end
fits in (2+h+delta/2)x(1+h+delta/2). Three such squares require the
asymmetric rectangle condition a+2b>=2sqrt(2) for (2+a)x(1+b), a,b<1.
Here 3(h+delta/2)<=2.80018<2sqrt(2). Each end therefore caps 2,
and the exact 70 attains it. This scope leaves all coordinated moves
of the retained lanes or banks unresolved, not a general n71 lower bound.
*/
function exactN105Grain(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[21478,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,1000],O=hf(S);
 for(let i=-3.5;i<=3.5;i++)for(let j=-3.5;j<=3.5;j++)if(Math.abs(i)!==3.5||Math.abs(j)!==3.5)p.push([add(O,m(d,i-j)),add(O,m(d,i+j)),1]);
 function cycle(x,y,t){for(let k=0;k<4;k++){p.push([x,y,t]);[x,y]=[sub(S,y),x];}}
 for(let i=0;i<4;i++)for(let j=0;j<4-i;j++)cycle([2000*i+1000,0],[2000*j+1000,0],0);

 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN105Grain(),null,2));

function exactN105Paid(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[21478,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,1000],O=hf(S);
 for(let i=-3.5;i<=3.5;i++)for(let j=-3.5;j<=3.5;j++)if(Math.abs(i+j)<5&&Math.abs(i-j)<5)p.push([add(O,m(d,i-j)),add(O,m(d,i+j)),1]);
 function cycle(x,y,t){for(let k=0;k<4;k++){p.push([x,y,t]);[x,y]=[sub(S,y),x];}}
 for(let i=0;i<4;i++)for(let j=0;j<4-i;j++)cycle([2000*i+1000,0],[2000*j+1000,0],0);

 for(let x of [[9739,0],[11739,0]])cycle(x,[1000,0],0);
 for(let t of [-1,0,1])cycle([10739,2000*t],[3000,0],0);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN105Paid(),null,2));

function chamberBernstein(){
 const C=[[1],[1,1],[1,2,1],[1,3,3,1],[1,4,6,4,1]];
 return [[880,1100],[850,1155],[815,1257]].map(([X,Y])=>{
 const p=[1000-X,1000-2*Y,4000,-1000-2*Y,1000+X];
 return [0,1,2,3].map(l=>{
 const a=Array.from({length:5},(_,k)=>p.reduce((sum,c,j)=>j<k?sum:sum+c*C[j][k]*l**(j-k)*4**(4-j),0));
 const b=Array.from({length:5},(_,k)=>a.reduce((sum,c,j)=>j>k?sum:sum+12*c*C[k][j]/C[4][j],0));
 if(Math.min(...b)<=0)throw Error('nonpositive');
 return Math.min(...b);
 });
 });
}
console.log(JSON.stringify(chamberBernstein(),null,2));

function exactN71Baseline(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[720,96],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,48];
 for(let [n,e] of [[7,0],[6,1]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];if(e)x=sub(S,x);else y=sub(S,y);p.push([x,y,0]);
 }
 for(let z of[-1,1]){let v=add([48,0],m(d,z)),n=z<0?5:4;for(let j=-n;j<=n;j++){
  const q=add(S,m(d,2*j));p.push([hf(add(q,v)),hf(sub(q,v)),1]);
 }}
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
console.log(JSON.stringify(exactN71Baseline(),null,2));

function exactN71EndControl(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[720,96],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,48];
 for(let [n,e] of [[7,0],[6,1]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];if(e)x=sub(S,x);else y=sub(S,y);p.push([x,y,0]);
 }
 for(let x of [[48,0],[144,0]]){let y=[48,0];p.push([x,y,0],[sub(S,y),sub(S,x),0]);}
 for(let z of[-1,1]){let v=add([48,0],m(d,z)),n=z<0?4:3.5;for(let j=-n;j<=n;j++){
  const q=add(S,m(d,2*j));p.push([hf(add(q,v)),hf(sub(q,v)),1]);
 }}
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
console.log(JSON.stringify(exactN71EndControl(),null,2));
