/*
Source-free n66 release/return and n146 split packet precursor.

At W=6.5+3d, d=1/sqrt(2), n66: two 5+h by 4+h rooms with T2 at each
corner and 3x3 central diamonds, facing 3 roles released per room.
The exact release count is 60. Four new upright centers at relative
±(1.5,.25), ±(.5,-.1) give true64 in the common notch. Among rejected
controls: original top apexes plus outward original U yield two cross
clashes; replacing them with inward original pair has one U-U clash.
No hard65 or66.

Proof for placements wholly contained in this central chamber with
the 60 fixed. Relative to center, b=h/2,a=1-b, positive-half x in
[0,2+b]; upper edge 2-2d+||x-1.5|-d| and lower edges
-(2-2d+1.5-d)-x on [0,b], -a on [b,1+b], -b on [1+b,2+b],
with vertical joins and centrally inverted negative half. Erode by
an incircle of radius .5. For center x>=0, x<=1.5+b<1.811, set
S(z)=sqrt(.25-z²). Lower y>=-a+S(max(0,b-x)) until x=1+b,
and y>=-b+S(max(0,1+b-x)) for x>=.811 (stronger at step);
upper y<=a-S(x+b) if x+b<.5; also y<=2-2d+G(z),
z=||x-1.5|-d|, G(z)=-S(z) for z<=d/2, z-d otherwise.
Erosion is with respect to the full central chamber, including the
negative half, not an artificial barrier at x=0.

These yield two diameter<1 bins per half. For x∈[.91,1.811],
use lower y>-.012, upper .586 through x1.68 and .406 after;
when opposite heights cross this break, high-left to low-right has
y_right>=.189. Squared diameter <=max(.77²+.598²,.901²+.418²).
For x∈[0,.91], [0,.25] uses [-.298,.520] (upper split at .152),
[.25,.91] uses [-.194,.422]. If one x<.25 and other <=.65,
max(.25²+.818²,.66²+.616²,.65²+.720²)<1 suffices.
If other x>=.65 and its y higher, use y<=.107 and .91²+.405²<1.
If its y lower, interval breaks .65,.835,.86,.91 have lower bounds
-.194,-.157,-.095. For first x>=.14 use
max(.695²+.714²,.72²+.677²,.77²+.615²)<1. Otherwise convexity of
a-S(x+b) gives endpoint 0 or .14, with 0 bounding by max of
.86²+.492² and .91²+.393². Thus 4 total even allowing other angles;
does not claim every outside placement is in these chamber bins.

n146 W12.556: 12x5 D packet at qmin=5,vmin=10-W with T9 NW,T7 SE,
T4 SW,T2 NE. Omit far east apex D and NW upright inward (0,8).
All144 after those two explicit omitted roles pass. The original
left-side four-row throat alone is too small for six arbitrary
units under these fixed corner tips. In R={0<=x<=3-min(y,H-y),
0<=y<=H}, H=3.556, centers x>1 must each choose upper or lower half
and have same-half diameter<1 by incircle against apex and toe;
others x in [.5,1] would need H>=1+3sqrt(.75) for four. Thus <=5
in that particular measured throat. East overhang and coordinated
departures remain unresolved. No scored n146 or numerical fit.
*/
function exactN66Repaid(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[3120,720],L=[1680,720],H=[1200,720],out=[],d=[0,240];
 for(let mode=0;mode<2;mode++){
 const p=[],clashes=[];function addSW(x,y,k){p.push([x,y,k],[sub(S,x),sub(S,y),k]);}
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<2;i++)for(let j=0;j<2-i;j++){
   if(ex&&ey&&j===0)continue;
   let x=[i*480+240,0],y=[j*480+240,0];if(ex)x=sub(L,x);if(ey)y=sub(H,y);addSW(x,y,0);
 }
 for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)if(i!==1||j!==1)addSW(add(hf(L),m(d,i-j)),add(hf(H),m(d,i+j)),1);
 for(let i=0;i<3;i++)for(let j=0;j<4;j++)p.push([[i*480+240,0],add(H,[j*480+240,0]),0],[add(L,[i*480+240,0]),[j*480+240,0],0]);
 if(mode){const O=hf(S);for(let z of[-1,1])for(let [x,y] of [[720,120],[240,-48]])p.push([add(O,[x*z,0]),add(O,[y*z,0]),0]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,240]:[240,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[240,240]:[480,0],v2=t!==f?[480,240]:[0,480];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))clashes.push([i,j]);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch,clashes});}
 return out;
}
console.log(JSON.stringify(exactN66Repaid(),null,2));

function exactN146Split(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[25112,0],out=[],d=[0,1000];
 for(let mode=0;mode<1;mode++){
 const p=[],clashes=[];
 for(let [ex,ey,n] of [[0,0,4],[1,1,2],[0,1,9],[1,0,7]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   if(n===9&&i===0&&j===8)continue;
   let x=[2000*i+1000,0],y=[2000*j+1000,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=0;i<12;i++)for(let j=0;j<5;j++)if(i!==11||j!==4){let q=add([10000,0],m(d,2*i+1)),v=add(sub([20000,0],S),m(d,2*j+1));p.push([hf(add(q,v)),hf(sub(q,v)),1]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))clashes.push([i,j]);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch,clashes});}
 return out;
}
console.log(JSON.stringify(exactN146Split(),null,2));
