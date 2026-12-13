/*
Clipped b=5 room and paid anisotropic rectangular junction. Source-free.

The clipped room has |x|+|y|<=A=2.5+sqrt(2), |y|<=B=5/sqrt(2)-2.5.
Two rows of five axis-aligned squares plus two turned caps are exact 12.
To fit 13, each second extreme center must have |x|<2.45 (at most one
center per end). For x>=2.45, |y|>=.475 demands m+s<=2(B-.475) from
horizontal walls, so m>.990 and x+|y|+m>A. If two centers on that end
have x gap z, each |y|<.475 and the outer one |y|<=.758-z. Max squared
distance z²+(.475+min(.475,.758-z))² on z∈[0,.758] is <1.

Every triple must span at least D=.98 in x. Otherwise its two consecutive
y gaps each >.198 and <.874; the y-middle center cannot be between the
other two x positions (sum of required x gaps > .98). Reflect so other
centers both to the right. Required normals then have positive horizontal
component and opposite vertical signs. For upper angle alpha (c,s), its
wall half-span plus normal support is minimized among upright or aligned
bearings, hence at least .5+.5*s*(c+s). Likewise beta (C,S) for lower.
Projected inequalities, dividing by s and S, sum to a lower bound for
2B. Middle bearing minimizes piecewise-concave weighted support at one
of the normal alignments; say alpha. If alpha+beta<=pi/2, the expression is
F=c+(1-D*c)/s+(C+S)/2+(.5-(D-(c+s)/2)*C)/S.
The exact audit below proves F>=2.072>2B on that domain using
t=tan(alpha/2), u=tan(beta/2)=(1-t)*v/(1+t), 0<=t,v<=1.
Multiply by 4000*t*u*(1+t²)*(1+u²)*(1+t)^4; degree <=(8,4).
There are 1,600 fixed boxes and 72,000 exact Bernstein coefficients; none
negative. Zero-angle limit follows from the divergent positive terms.
If alpha+beta>=pi/2, bounding both middle supports at least .5 gives
sum >=G(alpha)+G(beta), G(theta)=.5(c+s)+tan(theta/2)+.02*cot(theta).
Without the cot terms G increases. Reduce pair to complementary angles
(or pi/4,pi/4) for a lower bound w+2/(w+1) with w>=1. If w>=1.14 this
exceeds 2.072; otherwise the smaller angle has sin<.16 and its positive
cot term alone exceeds .12, also sufficient.
Five consecutive disjoint-in-length triple spans between centers #2..#12
would give >=4.9, contradicting the second extreme rule. This only rules
out 13 wholly contained squares in the stated b=5 room. Cross-boundary
straddles and different rooms are not covered. No n629 score.

Two exact 11-square controls at height2.9: 5.5426406871 wide when two
quincunxes face over a bridge D, and 5.4426406871 using a merged 2x2
diamond cluster and one shared upright column to adjoining quincunx.
Both 55 pair/44 wall checks, real .1 contraction at same count.
The simple square lifts of these modules lose to owned S13; not a score.
*/
function exactN629Pocket(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,A=[384, -48+48*0],B=[-240,240],d=[0,48],cap=[240,0],p=[];
 // A=(2.0+2sqrt(2)?), exact A=2.5+sqrt(2), so scaled by 96 -> [240,96].
 const S=[240,96];
 for(let i=-2;i<=2;i++)for(let j of [-1,1])p.push([[96*i,0],[48*j,0],0]);
 for(let z of [-1,1])p.push([m(sub(S,d),z),[0,0],1]);
 let pairs=0,walls=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0],dd=t?[0,48]:[96,0];
  for(let [b,a] of [[add(y,e),B],[add(neg(y),e),B],[add(abs(add(x,y)),dd),S],[add(abs(sub(x,y)),dd),S]]){if(sg(sub(a,b))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const g=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(g.every(x=>x<0))throw Error('overlap');tangent+=g.every(x=>x<=0);pairs++;
  }
 }return {n:p.length,pairs,walls,tangent};
}
console.log(JSON.stringify(exactN629Pocket(),null,2));

function check629(){
const N=40,T=Array.from({length:5},()=>Array(9).fill(0n)),
F=[[0,40,2000,-1960],[40,-2288,4000,-10288,3960],[0,6000,0,6000],[40,-6288,4000,-14288,3960],[0,1960,-2000,3960]];
function C(n,r){let q=1;for(let i=1;i<=r;i++)q=q*(n+1-i)/i;return BigInt(q)}
for(let j=0;j<=4;j++)for(let l=0;l<=j;l++)for(let h=0;h<=4-j;h++)
 F[j].forEach((a,i)=>T[j][i+l+h]+=BigInt(a)*C(j,l)*C(4-j,h)*(l%2?-1n:1n));
const A=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function matrix(d,L){return A(N,b=>A(d+1,k=>A(d+1,j=>{let z=0n;for(let r=0;r<=Math.min(k,j);r++)z+=C(j,r)*BigInt(b)**BigInt(j-r)*C(k,r)*(BigInt(L)/C(d,r));return z*BigInt(N)**BigInt(d-j)})))}
const X=matrix(8,280),Y=matrix(4,12);
function dot(a,b){return a.reduce((s,c,i)=>s+c*b[i],0n)}
let lo=null,pos=null,neg=[],zeros=0;
for(let a=0;a<N;a++){const V=X[a].map(r=>T.map(q=>dot(r,q)));
for(let b=0;b<N;b++){let m=null;for(let r of V)for(let q of Y[b]){
let z=dot(r,q);if(z===0n)zeros++;if(z>0n&&(pos===null||z<pos))pos=z;if(m===null||z<m)m=z}
if(m<0n)neg.push([a,b,String(m)]);if(lo===null||m<lo)lo=m}}
return {N,boxes:N*N,coeff:N*N*9*5,scale:String(280n*12n*40n**12n),lo:String(lo),pos:String(pos),zeros,neg}
}
console.log(JSON.stringify(check629(),null,2));

function exactElevenBridges09(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,H=[2784,0],out=[],hy=hf(H);
 for(let mode=0;mode<2;mode++){
 const p=[],S=mode?[1152,2880]:[1248,2880];
 let X=mode?[[480,0],[576,1920],[672,2880]]:Array.from({length:4},(_,j)=>[480+96*j,960*j]);
 for(let x of X)for(let y of [[480,0],[2304,0]])p.push([x,y,0]);
 if(!mode){for(let x of [[528,480],[624,1440],[720,2400]])p.push([x,hy,1]);}
 else{
  const c=[528,960],d=[0,480];
  p.push([sub(c,d),hy,1],[add(c,d),hy,1],[c,sub(hy,d),1],[c,add(hy,d),1]);
  p.push([[624,2400],hy,1]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,480]:[480,0];
  for(let d of [x,y,sub(S,x),sub(H,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[480,480]:[960,0],v2=t!==f?[960,480]:[0,960];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,W:(S[0]+S[1]*Math.sqrt(2))/960,H:(H[0]+H[1]*Math.sqrt(2))/960,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactElevenBridges09(),null,2));
