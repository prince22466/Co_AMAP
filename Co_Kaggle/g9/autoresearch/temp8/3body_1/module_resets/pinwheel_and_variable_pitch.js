/*
Source-free exact 84 pinwheel and same-count variable-pitch improvement.

Pinwheel W=9+d, d=1/sqrt(2), 80 upright + 4 D at paired threshold labels,
one missing upright label (4,4). The central pinch is [4+d,5] along both
middle slices; not a whole-box exclusion. Exact84 loses S13 n84.
Separate literal double-carry attempt for n85 with missing (r,c)=(3,3):
both ordered row/column target sets {1,3,4,6,8}, two middle breaks must
share the freed registers. Let a=p(q=1), b=q(p=1), both in {3,4}; each
double reset forces the other 3,4 counterpart beyond the near arm (6 or8).
The unaffected upright label (a−1,b−2) must use H=0,V=1, and
(a−2,b−1) H=1,V=0 in shifted-bit units d. Their center differences
both have magnitude 1−d<1: strict overlap. This closes only the 16
literal simultaneous bit assignments, not other phases, one-axis
sharing, or unrestricted n85 with an independently moved vacancy.

Variable-pitch n94 exact at W=7+173/49 vs ordinary equal-count 45-degree
W0=7+5d. Keep T6 NW/SE, T3 SW/NE. For the eight rational packets with
center q0=±{5,15,27,37}/7 and axis (−.6,.8), consecutive q pitches are
[10,12,10,10,10,12,10]/7 so u=(.8,.6) longitudinal supports clear.
Transverse half-span 3.6 exceeds B=173/49; the actual tips and packet
faces alternate, so one may not replace native SAT by the strip width.
At NW nearest odd tip q_t, t=q0−q_t. For t<=−2/7 inner u-normal contact
pays .7B−.1t>=2.5. For t>=2/7 the outermost j=2 unit clears the x tooth
by >=.70816>.7, all j<=1 clear by v. Mirror on SE. Exact Qsqrt2 pair/wall
check confirms both layouts. The width improvement .004921661 is paid
at matched count but even 100-square upright grid beats both. No score.
*/
function exactN85Pinwheel(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],z=[0,0];
 for(let mode=0;mode<1;mode++){
 const S=[864,48],p=[], X=[3,3,8,8,-1,1,1,6,6],Y=[6,6,1,1,-1,8,8,3,3], bits=[0,0,1,1,-1,0,0,1,1];
 for(let i=0;i<9;i++)for(let j=0;j<9;j++)if(i!==4||j!==4)p.push([add([96*i+48,0],(j===4?bits[i]:i>=X[j])?d:z),add([96*j+48,0],(i===4?bits[j]:j>=Y[i])?d:z),0]);
 for(let [x,y] of [[3,1],[8,3],[1,6],[6,8]])p.push([[x*96,24],[y*96,24],1]);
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
 } out.push({mode,n:p.length,W:(S[0]+S[1]*Math.sqrt(2))/96,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN85Pinwheel(),null,2));

function exactN94VariablePitch(){
const A=10n,D=1960n,add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),hf=([a,b])=>{if(a%2n||b%2n)throw Error('half');return[a/2n,b/2n]},mul=([a,b],[c,d])=>[a*c+2n*b*d,a*d+b*c];
function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>2n*b*b)?sign(a):sign(b);}
const abs=x=>sg(x)<0?m(x,-1n):x,z=[0n,0n],ax=[[ [A,0n],z],[z,[A,0n]]],dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),sup=(axes,n)=>add(abs(dot(axes[0],n)),abs(dot(axes[1],n)));
return [0,1].map(mode=>{
const W=mode?[7n*D,5n*D/2n]:[D*516n/49n,0n],p=[],angles=mode?[[[0n,5n],[0n,5n]],[[0n,-5n],[0n,5n]]]:[[[8n,0n],[6n,0n]],[[-6n,0n],[8n,0n]]];
for(let [ex,ey,k] of [[0,0,3n],[1,1,3n],[0,1,6n],[1,0,6n]])for(let i=0n;i<k;i++)for(let j=0n;j<k-i;j++){
 let x=[D*i+D/2n,0n],y=[D*j+D/2n,0n];if(ex)x=sub(W,x);if(ey)y=sub(W,y);p.push([[x,y],ax]);
}
const q=mode?Array.from({length:8},(_,i)=>[0n,BigInt(2*i-7)*D/2n]):[-37n,-27n,-15n,-5n,5n,15n,27n,37n].map(n=>[n*D/7n,0n]);
for(let q0 of q)for(let j=-2n;j<=2n;j++){
 const t=hf(add(W,q0)),x=add(t,mode?[0n,-j*D/2n]:[-j*D*3n/5n,0n]),y=add(t,mode?[0n,j*D/2n]:[j*D*4n/5n,0n]);p.push([[x,y],angles]);
}
let pairs=0,walls=0,tangent=0,touch=0;
for(let i=0;i<p.length;i++){
 const [[x,y],a]=p[i];for(let [v,n] of [[x,ax[0]],[sub(W,x),ax[0]],[y,ax[1]],[sub(W,y),ax[1]]]){
 const g=sg(sub(m(v,2n*A*A),m(sup(a,n),D)));if(g<0)throw Error('wall '+mode+' '+i);touch+=g===0;walls++;}
 for(let j=0;j<i;j++){
 const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];const g=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(sup(a,n),sup(b,n)),D))));
 if(g.every(x=>x<0))throw Error('pair '+mode+' '+i+' '+j);tangent+=g.every(x=>x<=0);pairs++;
 }
}
return {mode,n:p.length,W:(Number(W[0])+Math.SQRT2*Number(W[1]))/Number(D),pairs,walls,tangent,touch};
});
}
console.log(JSON.stringify(exactN94VariablePitch(),null,2));
