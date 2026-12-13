/*
Source-free n150 paired 148 elbow and n404 abstract quadrature.

n150 generated control: two 32-unit elbows, one transposed, with outside
49+36-1 axial units; exact 148 at W12.770, 10878 pair and 592 wall checks.
Releasing the last diamond and one terminal axial in each elbow would need
three returns in each. For that released center register, retained crossing
lines narrow physical continuation to (2+t)x(1+t) with t=.770+(.770-d)/2,
d=1/sqrt(2), i.e. t=.801447. Alternative exit must pass a retained cut or
penetrate farther than its available near opening permits. No general
n150 exclusion and no score gain.

Useful side theorem: three unit squares fit (2+t)x(1+t) iff t>=2sqrt(2)/3.
For t<1, sort by x, say A,B,C. Write B's absolute sorted bearing c,s and
its axial radius z=(c+s)/2. An actual separating normal pointing from A
or C toward B must have positive inward horizontal component alpha
because height alone cannot pay two units: Q+beta*z_i>=beta for each.
For beta>=0 the projected bound for horizontal separation X plus the
outer square's radius is X+z_outer >=1+[Q_B-beta(Y-1)]/alpha, where
Y=y_B or H-y_B according to vertical sign. This uses
Q_outer+(alpha+beta)*z_outer>=alpha+beta.
For fixed B the quotient is piecewise affine in beta/alpha and its
minima lie at horizontal or either B normal. The lower bound sum
is concave in y_B, so use a top or bottom touching B and reflect.
For top touching B, down-pointing candidates cannot improve horizontal.
At opposite ends the useful up directions have (alpha,beta)=(c,s)
and (s,c), up to swapping if B's slope is reflected. Thus
W>=2+min(z,(.5-s(t-z))/c)+min(z,(.5-c(t-z))/s).
Choosing zero, one, or two nonhorizontal alternatives respectively
requires t>=c+s, t>=(1+cs)/(c+s), or t>=(c+s)/(1+cs).
The best is the last at c=s=d. Actual witness: two upright bottom
corners and a 45-degree square centered at (1+t/2,1+t-d);
its upper vertex touches the top and the native signed supports meet
both upright corners exactly. The n150 scoped opening falls below this.

n404: exact weighted phase event enumeration, same h=.565 and rational
panel family as prior screen. Nine .200-spaced probes with weights
2 corners, 1 edges, 0 center cap 5/12 per panel, and the same weight
caps 4/12 per arbitrary-bearing loose unit by the analytic torus
no-hit square and opposite-edge double occupancy. Necessary 5R+4B>=48,
so ten total roles need at least eight rational panels.
This script exhausts 67,600 joint residue roles and 21,944 symmetric
integer weight choices, source-free, no placement search. At spacing
.217 a center/edges/corners weighting 1/1/3 gives uniform 7/17 per
intact rational panel, with 393 distinct 5-class credit vectors.
For all nonnegative symmetric weights on these orbit sets, the three
attained vectors (1,0,2,0,2),(1,3,1,3,1),(0,1,2,1,2) mixed 1:6:10
give (7,28,28,28,28)/17, an exact matching lower certificate.
This optimized rule is for intact rational panels ONLY, not loose
returns. All-panel roles >=10 needed. Ten or more remain unresolved;
no candidate or score.
*/
function exactN150Elbows(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[5108,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[], ax=(x,y)=>p.push([[400*x+200,0],[400*y+200,0],0]);
 for(let i=0;i<7;i++)for(let j=0;j<7;j++)if(i!==6||j!==0)ax(i,5.77+j);
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)ax(6.77+i,j);
 let chamber=[];
 for(let i=0;i<4;i++)for(let j=0;j<4-i;j++)chamber.push([[400*i+200,0],[2308-400*j-200,0],0]);
 for(let i=0;i<5;i++)for(let j=0;j<5-i;j++)chamber.push([[2708-400*i-200,0],[400*j+200,0],0]);
 chamber.push([[200,0],[200,0],0]);
 for(let j=0;j<6;j++)chamber.push([[400,100+200*j],[400,100+200*j],1]);
 for(let [x,y,t] of chamber)p.push([x,y,t],[add(y,[2800,0]),add(x,[2400,0]),t]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,200]:[200,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[200,200]:[400,0],v2=t!==f?[400,200]:[0,400];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN150Elbows(),null,2));

function screen(){ const p=[[0,0,0]], mod=(x,n)=>(x%n+n)%n; for(const t of [200,217])for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++) if(i||j) p.push([t*(4*i+3*j),t*(4*j-3*i),(t===200?0:2)+Math.abs(i)+Math.abs(j)]); const classes=k=>[...new Set(p.map(v=>mod(v[k],1000)))].map(t=>p.map(v=>Math.floor((t-v[k])/1000))); let X=classes(0),Y=classes(1),states=0,shapes=[],seen=new Set(),both=new Set(); for(let m=1;m<=4;m++)for(let n=1;n<=4;n++){ let T=Array.from({length:25},(_,q)=>{let r=m*n;for(let b=0;b<5*n;b++)if(mod(7*b-q,25)<5*m)r--;return r}); let L=-100,H=-100,J=-100; for(let a of X)for(let b of Y)for(let r=0;r<25;r++){ states++;let d=[0,0,0,0,0]; for(let i=0;i<p.length;i++)d[p[i][2]]+=T[mod(r+a[i]-7*b[i],25)]; let lo=d[1]+2*d[2],hi=d[3]+2*d[4]; L=Math.max(lo,L);H=Math.max(hi,H);J=Math.max(lo+hi,J); seen.add(d.join(','));if(lo===5&&hi===5)both.add(d.join(',')); } shapes.push([m,n,L,H,J]); }
let Z=[...seen].map(v=>v.split(',').map(Number));let Q=Z.filter(v=>!Z.some(w=>w!==v&&w.every((x,j)=>x>=v[j]))); let result=1,den=1,weights=[],nw=0,active=[]; for(let a=0;a<=2;a++)for(let b=0;b<=18;b++)for(let c=0;c<=18-b;c++)for(let d=0;d<=18-b-c;d++)for(let e=0;e<=18-b-c-d;e++){ let M=a+4*(b+c+d+e);if(M===0)continue; nw++;let mx=-1000000;for(let [f,g,h,i,j] of Q)mx=Math.max(mx,a*f+b*g+c*h+d*i+e*j); if(mx*den<result*M){result=mx;den=M;weights=[a,b,c,d,e];active=Q.filter(([f,g,h,i,j])=>a*f+b*g+c*h+d*i+e*j===mx)} } if(states+nw>100000)throw Error('cap'); return {states,nw,shapes,distinct:seen.size,undominated:Q.length,both:[...both],result,den,weights,active}; }
console.log(JSON.stringify(screen(),null,2));
