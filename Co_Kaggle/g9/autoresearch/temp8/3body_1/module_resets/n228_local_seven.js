/*
Source-free n228 local narrowed control at W=15.565 (h=113/200).
Retain 201 upright host roles from the original marker chart. Retype
each previous 3x3 D patch: keep an oblique central plus (five actual
unit squares at O,O±e,O±f; e=(3,2)/sqrt(13),f=(-2,3)/sqrt(13)),
and pay two upright y satellites O±(.2825,1.7825). Reflect local y
for the opposite hand. Exact Q(sqrt(13)) verifies 222 in both global
chirality controls, all 24,531 pairs and 888 walls. The desire was
nine returns per packet; only seven are paid, six short across three.

No arbitrary-angle new return whose center lies inside the retained
local guard rectangle |x|<=2.2825, |y|<=1.7825 (coordinates relative
to O) can coexist with these seven and the actual nearby guards.
The nearest U side rows (x=±2.2825 at y=±.7825,±1.7825) give
|x|<1.37 by incircle against their solids, not center tests only.
Upper/lower guard U and satellites similarly force |y|<.87.
Then half-turn x>=0: y>=0 lies <1 from NE arm except boundary origin
occupied; y<0,x<=1 lies <1 from SE arm; y<=-.26,x>=1 also lies <1
from SE via .816²+.573²<1; -.26<y<0,x>=1 lies <1 from NE via
.538²+.815²<1. Reflection handles opposite chirality.
At common marker x-phase offset -.07, each five-tile plus actually
covers five markers (regardless of local y-handedness); an attempted
213U inventory leaves only twelve across three, hence the earlier
4-marker centered slice was not a license to add two naked x U.
This is a fixed local guard bound, not a global n228 exclusion.
No score-qualified placement, fitting, or Kaggle run.
*/
function exactN228LocalSeven(){
 const D=5200n,A=26n,z=[0n,0n],add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+13n*b*d,a*d+b*c],half=([a,b])=>[a/2n,b/2n];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>13n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?m(x,-1n):x, dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),aU=[[[A,0n],z],[z,[A,0n]]],aD=[[[0n,401n],[0n,401n]],[[0n,-401n],[0n,401n]]];
 const S=[D*3113n/200n,0n],h=[D*113n/200n,0n],r2=[2n*D,0n],Sup=(a,n)=>add(abs(dot(a[0],n)),abs(dot(a[1],n)));
 const res=[];
 for(let sign of [1n,-1n]){
 const p=[],X=[],Y=[],I=[2,7,12];
 for(let k of I){for(let j=k-2;j<=k+1;j++)X[j]=k+1;X[k+2]=k+3;for(let i=k-2;i<=k+2;i++)Y[i]=k;
  const x=add([D*BigInt(k)+D/2n,0n],half(h)),y=add([D*BigInt(k),0n],half(h));
  const e=[0n,6n],f=[0n,4n*sign],axes=[[e,f],[m(f,-1n),e]];
  p.push([[x,y],axes]);
  for(let u of [-1n,1n]){
    p.push([[add(x,[0n,u*3n*D/13n]),add(y,[0n,u*2n*sign*D/13n])],axes],
           [[add(x,[0n,-u*2n*sign*D/13n]),add(y,[0n,u*3n*D/13n])],axes],
           [[add(x,[u*113n*D/400n,0n]),add(y,[u*sign*713n*D/400n,0n])],aU]);
  }
 }
 for(let i=0;i<15;i++)for(let j=0;j<15;j++)if(!I.some(k=>Math.abs(i-k)+Math.abs(j-k+.5)<=1.5))p.push([[add([D*BigInt(i)+D/2n,0n],i>=X[j]?h:z),add([D*BigInt(j)+D/2n,0n],j>=Y[i]?h:z)],aU]);
 let pairs=0,walls=0,tangencies=0;
 for(let i=0;i<p.length;i++){
  const [[x,y],a]=p[i];for(let [v,n] of [[x,aU[0]],[sub(S,x),aU[0]],[y,aU[1]],[sub(S,y),aU[1]]]){if(sg(sub(m(v,2n*A*A),m(Sup(a,n),D)))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];
   // Exact axial envelope broadphase: each unit half-span <=1/sqrt(2).
   if(sg(sub(abs(dd[0]),r2))>0||sg(sub(abs(dd[1]),r2))>0){pairs++;continue;}
   const G=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(Sup(a,n),Sup(b,n)),D))));
   if(G.every(q=>q<0))throw Error('pair '+i+' '+j+' '+sign);if(G.every(q=>q<=0))tangencies++;pairs++;
  }
 }res.push({sign:Number(sign),n:p.length,pairs,walls,tangencies});
 }
 return res;
}
console.log(JSON.stringify(exactN228LocalSeven(),null,2));
