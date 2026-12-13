/*
Source-free n147 shifted rows and finite staggered seam controls.

n147 directionally shifted D lanes under SW T2, NE reflected T3 minus
world LL(W-1,W-3), T9 NW, T10 SE. Three lanes v=-.5-2d,-.5,-.5+2d
with 13,12,13 D at W0=10.5+3d (exact146); at W+=3.5+13d the middle
has 13, paying exact147. Low row starts q=3.5 and uses its side tooth
a bit differently from high/middle q=3+d. Both wide/short controls pass;
true n147 at W0 remains unpaid. Guarded target .00245142 only if legal.

Staggered seam: W=k+delta, delta=4d-2, t=d(x-y+k), v=d(x+y-k),
d=1/sqrt(2). Retain SW T(k−1), NE T(k−2). Start sparse tilted sequence
at t=i*d, alternating lower/upper. At i=3,6,...,2k−3 replace one sparse
with two units at t=i*d±.5, v=.5 lower or B−.5 upper, B=(1+2delta)d.
Move its same-layer neighbors i±2 outward in t by sigma=1.5−2d and
adjust their v support, giving exact k²+floor((2k−3)/3), here checked
for k=9,12. Neighbor cost 2d+sigma−.5=1; untouched gaps≥2d−2sigma;
opposite dense pair gap≥3d−1>1, and cross groups with one sparse
pay Δv>=1. Walls close exactly on the first moved sparse port.
This isolated insertion cannot shrink: between neighboring flank
centers need span 3, at most 4d+2sigma with sigma<=sqrt(2)*(delta−delta*),
delta*=2.5d−1. Thus it requires delta>=4d−2.
At delta* the different 2→3 insert is physical, k=7 exact51, but less
frequent and still wider than S13. Same-count positive geometry,
not a new score or general limit.
*/
function exactN147Strip(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48];
 for(let mode=0;mode<2;mode++){
 const S=mode?[336,624]:[1008,144],p=[];
 for(let [ex,ey,n] of [[0,0,2],[0,1,9],[1,0,10]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)if(i!==2||j!==0){let x=[i*96+48,0],y=[j*96+48,0];p.push([sub(S,y),sub(S,x),0]);}
 for(let k=-1;k<=1;k++){let v=add([-48,0],m(d,2*k));for(let i=0;i<(mode||k!==0?13:12);i++){
  let q=add(k<0?[336,0]:[288,48],m(d,2*i));p.push([hf(add(q,v)),hf(sub(q,v)),1]);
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
console.log(JSON.stringify(exactN147Strip(),null,2));

function exactStaggeredSeam(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],b=[384,-144],sigma=[144,-96];
 for(let k of [9,12]){
 const mode=k,S=[96*(k-2),192],p=[];
 for(let [ex,ey,n] of [[0,0,k-1],[1,1,k-2]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 const chosen=Array.from({length:Math.floor((2*k-3)/3)},(_,i)=>3*(i+1));
 function at(t,v){p.push([mulD(add(t,v)),add([96*k,0],mulD(sub(v,t))),1]);}
 for(let i=1;i<=2*k-1;i++){
  const t=m(d,i),lower=i%2===1;
  if(chosen.includes(i)){const v=lower?[48,0]:sub(b,[48,0]);at(add(t,[48,0]),v);at(sub(t,[48,0]),v);continue;}
  const j=chosen.find(j=>Math.abs(i-j)===2),h=j===undefined?[96,-48]:add([96,-48],sigma);
  at(j===undefined?t:add(t,m(sigma,Math.sign(i-j))),lower?h:sub(b,h));
 }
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
console.log(JSON.stringify(exactStaggeredSeam(),null,2));

function exactStaggeredSeam51(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],b=[240,-48],sigma=[144,-96];
 for(let k of [7]){
 const mode=k,S=[96*(k-1),120],p=[];
 for(let [ex,ey,n] of [[0,0,k-1],[1,1,k-2]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 function at(t,v){p.push([mulD(add(t,v)),add([96*k,0],mulD(sub(v,t))),1]);}
 for(let i=1;i<=13;i++)if(![3,5,8,10].includes(i))at(m(d,i),i%2?[96,-48]:sub(b,[96,-48]));
 for(let j of [-1,0,1]){at(add(m(d,4),[96*j,0]),[48,0]);at(add(m(d,9),[96*j,0]),sub(b,[48,0]));}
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
console.log(JSON.stringify(exactStaggeredSeam51(),null,2));
