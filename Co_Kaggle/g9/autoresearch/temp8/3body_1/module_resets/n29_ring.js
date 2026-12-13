/*
n29 fixed rational ring. Exact held 24 at W=5+2/sqrt(5), 276 pair/96 wall
predicates. The 20 upright and four tilted outer squares leave a re-entrant
central space; simply counting its area does not exclude five more.

Disk cover (r=1/sqrt(5), a=.5+r). Use C4 and x>=|y|; a center at radius
>=.85 has x>.60. Centers are bounded by x<=2+r from the wall. Where
x>=1+a, the outer upright column and its clockwise D/F cover y, allowing
distance at most r from at least one held upright. For x<=1+a, y<=-.5,
the clockwise C rectangle [a,1+a] x [-1.5,-.5] is strictly within .5:
if x<a then y>-1; otherwise use y>=-1-a. For y>.5, use the nearer of C/B,
with x miss <=r/2 and y miss <r. For -.5<y<-.08, use clockwise C:
x>=sqrt(.85^2-.5^2)>.687, misses <=.261 and .42. In the rest use E's own
coordinates U=r(2x+y),V=r(2y-x), bounded by .720<U<1.967 and -.943<V<.141.
Its rectangle is [3.5r-.4,3.5r+.6] x [-.5r-.6,-.5r+.4], so misses are
at most .446 and .120; these cannot clear an incircle of radius .5.
Remaining centers have radius <.85. Among five, consecutive angles include
a gap <=72 degrees; the pair distance is at most max(.85,1.70 sin36°)<1.
Thus at most four further squares with all 24 fixed, at this exact width.
This is not a bound for unrestricted n29 or a wider ring.

Two-vacancy structural test control (not an n52 offer): in a size 4+.690
square start 4x4 upright, delete integer LL (0,0),(1,0),(3,2),(3,3), insert
(.845,0),(3,2.845). Both marker deficits move; horizontal row is 0 and
vertical column is 3, independently. Corresponding n52 analysis at W
7.690 rejects retaining 47 upright plus five arbitrary squares:
if both deficit axes vary, another unit cannot transfer diagonally and
the vacancy labels are one horizontal and one vertical path, disjoint.
If one axis is fixed, charge each repeated row by four endpoint incidences,
or each of two distinct rows by its exclusive path. Nearest coordinates
mean distance to EACH independent phase union of marker intervals, <=.345,
not nearest at an arbitrary common phase. The chosen opposite phase and
a coordinate forcing radius .3615 give a marker inside the incircle.
Tight paired-center boxes (<=.967x.294 or <=.9835x.244) force both bearings
within 30deg of axial, strengthening the radius to .377; the resulting box
has diagonal <1. A lone full label box <=.984x.984 pays at most two,
as geometry requires incompatible bearing signs for a potential triple.
Together at most four extras per two holes; a successful layout at this
width requires 6+ nonuprights. No numerical fit or claim at wider slack.
*/
function exactN29Ring(){
 const D=1000n,div=(a,b)=>{if(a%b)throw Error('nonintegral coefficient');return a/b;};
 const add=([a,b],[c,d])=>[a+c,b+d], neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),mul=([a,b],[c,d])=>[div(a*c+5n*b*d,D),div(a*d+b*c,D)],half=([a,b])=>[div(a,2n),div(b,2n)];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>5n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,dot=(a,b)=>add(mul(a[0],b[0]),mul(a[1],b[1]));
 const O=[[D,0n],[0n,0n]],P=[[0n,0n],[D,0n]],U=[[0n,400n],[0n,-200n]],V=[[0n,200n],[0n,400n]];
 const S=[5000n,400n],H=S,p=[];
 const offset=[2500n,200n];
 const cs=[[[2000n,200n],[0n,-200n]],[[2000n,200n],[1000n,200n]],[[1000n,0n],[1000n,200n]],[[1000n,200n],[2000n,200n]],[[2000n,200n],[2000n,200n]],[[1500n,60n],[500n,-20n]]];
 const rot=([x,y])=>[neg(y),x];
 for(let [i,c] of cs.entries()){let u=i===5?[[0n,400n],[0n,200n]]:O,v=i===5?[[0n,-200n],[0n,400n]]:P;
    for(let k=0;k<4;k++,c=rot(c),u=rot(u),v=rot(v))p.push([[add(c[0],offset),add(c[1],offset)],u,v]);
 }
 let pairs=0,walls=0,tangencies=0;
 const r=(t,a)=>half(add(abs(dot(t[1],a)),abs(dot(t[2],a))));
 for(let i=0;i<p.length;i++){
  const A=p[i], [x,y]=A[0];
  for(let [dist,e] of [[x,O],[sub(S,x),O],[y,P],[sub(H,y),P]]){if(sg(sub(dist,r(A,e)))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const B=p[j],v=[sub(x,B[0][0]),sub(y,B[0][1])],m=[A[1],A[2],B[1],B[2]].map(e=>sg(sub(abs(dot(v,e)),add(r(A,e),r(B,e)))));
   if(Math.max(...m)<0)throw Error('collision '+i+' '+j);if(Math.max(...m)===0)tangencies++;pairs++;
  }
 }
 return {n:p.length,pairs,walls,tangencies};
}
console.log(JSON.stringify(exactN29Ring(),null,2));
