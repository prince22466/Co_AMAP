/*
Source-free n124 and n129 exact controls.

n124 all-solid and all-four-retyped-tip versions at W=6+8d, d=1/sqrt(2),
each fit 124 and tie S13. Four T5 upright banks. Inner coordinates have
64 45-degree positions with indices -3.5..3.5. In changed variant replace
the four tips (±3.5,±3.5) by world-uprights at (±3.75,±3.75).
The whole count and all pair/wall checks pass, but merely changing tips
does not create chord budget for narrower W11.615. No layout at that width.

n129 target W=9+2sqrt(2). Retain 116: SW/NE T3, NW/SE T8 and two 4x4
diamond solids. Centered chamber coordinates x=d(X+Y-W),y=d(X-Y)
bounded by |x|<=A=5d-2, |y|<=2+dist(x,(2 integers+1)d).
Twelve diagonal units attain exact128 at 11.82842712474619, which is 0.00333515653 wider than S13 11.825091968213698.
With this exact chart, contained occupants at bearings 0 or45 only
cannot reach 13. Let b=A-d=4d-2, a=b/3, g=2d-2a; 4g=4-2a.
D (axis in chamber) centers |x|<=A-.5, |y|<=1.5+(d-.5-|x|)_+;
U (diamond) centers |x|<=b, |y|<=2-d+dist(x,(2 integers+1)d).
Split centers into |x|<a and two sides. In one side, DD vertical gaps
>=1, UU>=g, DU>=.9477>g; extremes |y|<=2-a. Five requires all U
alternating x=a,b or negative, y=-2g,-g,0,g,2g. Then U at the inner column
exclude any center occupant by the shorter horizontal/vertical separating
gap. So a side of five gives at most ten overall. Otherwise both sides
<=4. Middle five DD cannot fit by span; mixed DU gap>=r=1+d-2a,
UU>g. Two switches incur 2r+2g>4; one switch ends with D and incurs
r+3g>3+d. Five U would need vertical span strictly >8d-6a-|x1|-|x5|
=4-|x1|-|x5|, exceeding their endpoint capacity. Thus middle <=4.
These use the exact mixed SAT condition
|dx|>=.5+d, |dy|>=.5+d or |dx|+|dy|>=1+d.
Arbitrary bearings, crossing the chamber boundary, or changing the
retained solid/banks remain outside the proof. No score gain.
*/
function exactN124Tips(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[576,384],O=hf(S),out=[];
 for(let mode=0;mode<2;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<5;i++)for(let j=0;j<5-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-3.5;i<=3.5;i++)for(let j=-3.5;j<=3.5;j++){
 let t=1,x=i,y=j;if(mode&&Math.abs(i)===3.5&&Math.abs(j)===3.5){x=Math.sign(i)*3.75;y=Math.sign(j)*3.75;t=0;}
 p.push([add(O,mulD([96*(x-y),0])),add(O,mulD([96*(x+y),0])),t]);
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
console.log(JSON.stringify(exactN124Tips(),null,2));

function exactN129Shoulder(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[864,192],O=hf(S),out=[],d=[0,48];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,3],[1,1,3],[0,1,8],[1,0,8]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let z of [[192,96],[672,96]])for(let i=-1.5;i<=1.5;i++)for(let j=-1.5;j<=1.5;j++)p.push([add(z,m(d,i-j)),add(z,m(d,i+j)),1]);
 for(let x=-1;x<=1;x++)for(let y of [-1.5,-.5,.5,1.5])p.push([add(O,m(d,x+y)),add(O,m(d,x-y)),1]);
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
console.log(JSON.stringify(exactN129Shoulder(),null,2));
