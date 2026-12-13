/*
Source-free n70 inventory gates and n172 paid chiral packets.

At W=6+2sqrt(2), generated 4T3+4x4 Diamond 40 fits in SW, then two upright
wings add 28 for exact68. At this W, two proposed inventory changes fail:
- +2 invisible extras on a 45-degree 4x4 solid plus 52 uprights. The solid
  consumes at least 12 markers at every generic phase so 52U saturates.
  Attaining 12 for all phases pins the two transformed offsets at opposite
  parity and the solid's center to the phase midpoint. On six affected
  interior vertical rails the solid catches 4/2/0 marks by center distance
  .5/1.5/2.5. The residual is split into contiguous end slivers bounded by
  2 eta=.171573, eta=(1-delta)/2. An invisible arbitrary-angle unit needs
  both neighboring interior rails, at least 4d-3delta=.343146 per rail.
  A wall slot is impossible by w/(1+cs)>=2sqrt(2)/3. Two extra units would
  have to occupy the same two exterior rails, but each requires their
  combined chord >=2(sqrt(2)-delta), hence total >2delta. Different
  upright/core count or moved/off-angle solid not covered.
- Two 45-degree 4x2 plates plus54U. Each needs >=5 markers at any phase;
  keeping only five means five consecutive integer q lines and two
  opposite-parity v lines. A 2-unit-width v interval has exactly two
  only within .085786 of a half-integer phase. The generic v-phase span
  has radius 2 eta=.171573, so this cannot hold for all phases; at an
  open phase one plate uses ≥6 and the other ≥5. No broader exclusions.

n172 matched 11.5+3d uses T11 NW/T10 SE/T2 SW/T2 NE and15 packets3D,
d=1/sqrt(2). Retain full upright inventory at W=W0-.000220.
tau=9/20000, C=1/sqrt(1+tau²), b=d(1+3tau), p=2bi for i=-7..7.
e,o nearest even/odd integers to p with larger tie, sigma=e-o. Packet
centers in q=x+y,v=x-y are (W+p,.5+sigma*tau*(p-(e+o)/2)); rotate each
packet with physical squares angle45-atan(sigma*tau) and traverse its
three diametrically collinear centers. Phase-locked parity contacts
permit a real same-count .000220 improvement with all packet pitches and
walls paid. The original 45-degree pitch geometry cannot fit this new
W at i=1 even allowing the packet's v center to move, because both
opposite support tips fall within its constant-width q slice.
Exact Q(sqrt(2),sqrt(400000081)) native SAT with rigorous integer
radical brackets checks all 14,706 pairs/688 walls, each case. The new
W13.62110034356 still loses pinned S13 13.61468985328; no score.
*/
function exactN70Elbow(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[576,192],M=[384,192],O=hf(M),d=[0,48],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<3;i++)for(let j=0;j<3-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(M,x);if(ey)y=sub(M,y);p.push([x,y,0]);
 }
 for(let i=-1.5;i<=1.5;i++)for(let j=-1.5;j<=1.5;j++)p.push([add(O,m(d,i-j)),add(O,m(d,i+j)),1]);
 for(let i=0;i<2;i++)for(let j=0;j<6;j++)p.push([add(M,[i*96+48,0]),[j*96+48,0],0]);
 for(let i=0;i<8;i++)for(let j=0;j<2;j++)p.push([[i*96+48,0],add(M,[j*96+48,0]),0]);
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
console.log(JSON.stringify(exactN70Elbow(),null,2));

function exactN172Chiral(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[1104,144],out=[],d=[0,48];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,2],[1,1,2],[0,1,11],[1,0,10]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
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
console.log(JSON.stringify(exactN172Chiral(),null,2));

function exactN172ChiralPaid(){
 const N=400000081n,NN=[1n,2n,N,2n*N],zero=[0n,0n,0n,0n,1n];
 function abs(a){return a<0n?-a:a;}function gcd(a,b){a=abs(a);b=abs(b);while(b)[a,b]=[b,a%b];return a;}
 function red(a){let d=a.pop(),g=a.reduce((n,x)=>gcd(n,x),d);return [...a.map(x=>x/g),d/g];}
 function rat(a,d=1){return [BigInt(a),0n,0n,0n,BigInt(d)];}function rad(a,k,d=1){let z=rat(0,d);z[k]=BigInt(a);return z;}
 function add(x,y){return red([...x.slice(0,4).map((v,i)=>v*y[4]+y[i]*x[4]),x[4]*y[4]]);}
 function neg(x){return [...x.slice(0,4).map(v=>-v),x[4]];}function sub(x,y){return add(x,neg(y));}
 function mul(x,y){let z=[0n,0n,0n,0n,x[4]*y[4]];for(let i=0;i<4;i++)for(let j=0;j<4;j++)z[i^j]+=x[i]*y[j]*NN[i&j];return red(z);}
 const half=x=>mul(x,rat(1,2)),num=x=>x.slice(0,4).reduce((a,v,i)=>a+Number(v)*Math.sqrt(Number(NN[i])),0)/Number(x[4]);
 function isqrt(x){if(x===0n)return 0n;let y=1n<<BigInt(Math.ceil(x.toString(2).length/2));while(true){let z=(y+x/y)/2n;if(z>=y)return y;y=z;}}
 const P=10n**50n,radLo=NN.map(x=>isqrt(x*P*P)),radHi=NN.map((x,i)=>radLo[i]+BigInt(radLo[i]*radLo[i]!==x*P*P));
 function sg(x){if(x.slice(0,4).every(y=>y===0n))return 0;let lo=0n,hi=0n;for(let i=0;i<4;i++){lo+=x[i]*(x[i]<0n?radHi[i]:radLo[i]);hi+=x[i]*(x[i]<0n?radLo[i]:radHi[i]);}if(lo>0n)return 1;if(hi<0n)return -1;throw Error('unresolved');}
 const ab=x=>sg(x)<0?neg(x):x,dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),one=rat(1),sup=(A,n)=>half(add(ab(dot(A[0],n)),ab(dot(A[1],n))));
 const t=rat(9,20000),D=rad(1,1,2),C=rad(20000,2,N),B=mul(D,add(one,mul(rat(3),t))),W=add(sub(rat(23,2),rat(22,100000)),mul(rat(3),D));
 const ax=[[one,zero],[zero,one]],p=[];
 for(let [ex,ey,k] of [[0,0,2],[1,1,2],[0,1,11],[1,0,10]])for(let i=0;i<k;i++)for(let j=0;j<k-i;j++){
  let x=rat(2*i+1,2),y=rat(2*j+1,2);if(ex)x=sub(W,x);if(ey)y=sub(W,y);p.push([[x,y],ax]);
 }
 const sigma=[];
 for(let i=-7;i<=7;i++){const P=mul(B,rat(2*i)),q=num(P),e=2*Math.floor((q+1)/2),o=2*Math.floor(q/2)+1,u=e-o,st=mul(rat(u),t);
  if(sg(sub(ab(sub(P,rat(e))),one))>0||sg(sub(ab(sub(P,rat(o))),one))>0)throw Error('nearest parity');
  sigma.push(u);const Q=add(W,P),V=add(rat(1,2),mul(st,sub(P,rat(e+o,2))));
  const c=mul(mul(D,C),add(one,st)),s=mul(mul(D,C),sub(one,st)),A=[[c,s],[neg(s),c]];
  for(let j=-1;j<=1;j++){let Dj=mul(mul(rat(2*j),D),C),xq=sub(Q,mul(st,Dj)),xv=add(V,Dj);p.push([[half(add(xq,xv)),half(sub(xq,xv))],A]);}
 }
 let pairs=0,walls=0,tangent=0,touch=0;
 for(let i=0;i<p.length;i++){
  const [[x,y],A]=p[i];for(let [z,n] of [[x,ax[0]],[sub(W,x),ax[0]],[y,ax[1]],[sub(W,y),ax[1]]]){
   const g=sg(sub(z,sup(A,n)));if(g<0)throw Error('wall '+i);touch+=g===0;walls++;
  }
  for(let j=0;j<i;j++){
   const [[u,v],B]=p[j],dd=[sub(x,u),sub(y,v)];const g=[...A,...B].map(n=>sg(sub(ab(dot(dd,n)),add(sup(A,n),sup(B,n)))));
   if(g.every(x=>x<0))throw Error('pair '+i+' '+j);tangent+=g.every(x=>x<=0);pairs++;
  }
 }
 return {n:p.length,W:num(W),pairs,walls,tangent,touch,sigma};
}
console.log(JSON.stringify(exactN172ChiralPaid(),null,2));
