/*
Source-free exact 668 with noninterleaving 12-unit rational-angle columns.
Square W=26.495, 452 upright (two T18 and two 55-unit ends), 216 tilted.
t=ax+ry,z=rx-ay, a=(5+sqrt(7))/8,r=(5-sqrt(7))/8,b=a-r,p=a+r=5/4.
Per-column t slab [q,q+1] is spaced by one; its upper z clearance is
the minimum over facing stair cones at their predecessor/successor
tips, namely U(q)=rD-bJ+F(R), D=7.495, J=floor((q+1-aD)/p),
R=q+1-aD-pJ, F=min((r/a)*max(0,R-1),-b+(a/r)*(p-R)).
Opposite lower bound by half-turn at q'=pW-1-q. This produces the
12 actually paid per column; source-free independent verifier uses
exact Q(sqrt(7)) and rigorous broadphase intervals (still checks all
222,778 pairs and 2,672 walls). Pure upright 26x26 already fits 676.

Scoped rejection for extra gain in the same no-interleaving family.
k variable; W=k+.495, D=7.495 and two opposite T_{k-8±j}, |j|<=3.
If T_l(j) denotes earliest front needed for the l-th column unit,
T_l(j)>=ar*l+a*max(0,l-8-j-L*[l=12]), L=(a/r)*(D+4-12a).
The unconstrained continuous total bound with 0..12 squares per
column is <k²+1.1 at |j|<=3. At least the first five row thresholds
have 2*T_l=9*l/16 and distinct residues pairwise separated by >=1/8
modulo 1, so integer column floor losses >=1.25 under any common end
phase. Hence no k²+1 under these registrations (not a general bound
with different geometry or interleaved rows). No fitting or score.
*/
function exactVariableCarrier668(){
 const P=10n**35n;function isqrt(x){if(x===0n)return 0n;let y=1n<<BigInt(Math.ceil(x.toString(2).length/2));while(true){let z=(y+x/y)/2n;if(z>=y)return y;y=z;}}
 const sLo=isqrt(7n*P*P),sHi=sLo+1n,sqrt2Hi=isqrt(2n*P*P)+1n;
 const absn=x=>x<0n?-x:x;function gcd(a,b){a=absn(a);b=absn(b);while(b)[a,b]=[b,a%b];return a;}
 function red(a,b,d){if(d<=0n){if(d===0n)throw Error('division by zero');a=-a;b=-b;d=-d;}const g=gcd(gcd(a,b),d);return[a/g,b/g,d/g];}
 const R=(a,b=0,d=1)=>red(BigInt(a),BigInt(b),BigInt(d));
 const add=([a,b,d],[c,e,f])=>red(a*f+c*d,b*f+e*d,d*f),neg=([a,b,d])=>[-a,-b,d],sub=(a,b)=>add(a,neg(b)),mul=([a,b,d],[c,e,f])=>red(a*c+7n*b*e,a*e+b*c,d*f),div=(a,[b,c,d])=>mul(a,red(b*d,-c*d,b*b-7n*c*c));
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>7n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,min=(a,b)=>sg(sub(a,b))<0?a:b,max=(a,b)=>sg(sub(a,b))>0?a:b,num=([a,b,d])=>(Number(a)+Math.sqrt(7)*Number(b))/Number(d);
 function floorDiv(x,d){return x>=0n?x/d:-((-x+d-1n)/d);}
 function iv([a,b,d]){let lo=a*P+b*(b>=0n?sLo:sHi),hi=a*P+b*(b>=0n?sHi:sLo);return[floorDiv(lo,d),-floorDiv(-hi,d)];}
 const z=R(0),one=R(1),half=R(1,0,2),W=R(5299,0,200),p=R(5,0,4),a=R(5,1,8),r=R(5,-1,8),b=sub(a,r),D=R(1499,0,200);
 const upright=[[one,z],[z,one]],tilted=[[a,r],[r,neg(a)]],dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),sup=(a,n)=>mul(half,add(abs(dot(a[0],n)),abs(dot(a[1],n))));
 const pset=[];function addSq(x,y,type){pset.push({x,y,xi:iv(x),yi:iv(y),t:type});}
 for(let i=0;i<18;i++)for(let j=0;j<18-i;j++){let x=R(2*i+1,0,2),y=R(2*j+1,0,2);addSq(x,sub(W,y),0);addSq(sub(W,x),y,0);}
 const J=[8,9,10,11,9,6,2];for(let i=0;i<J.length;i++)for(let j=0;j<J[i];j++){let x=R(2*i+1,0,2),y=R(2*j+1,0,2);addSq(x,y,0);addSq(sub(W,x),sub(W,y),0);}
 const B=mul(p,W),T=mul(half,sub(B,R(18)));
 for(let i=0;i<18;i++){
  const q=add(T,R(i)),w=div(sub(add(q,one),mul(a,D)),p),j=Math.floor(num(w));
  if(sg(sub(w,R(j)))<0||sg(sub(w,R(j+1)))>=0)throw Error('floor');
  const K=sub(sub(add(q,one),mul(a,D)),mul(p,R(j)));
  const F=min(mul(div(r,a),max(z,sub(K,one))),add(neg(b),mul(div(a,r),sub(p,K))));
  const U=add(sub(mul(r,D),mul(b,R(j))),F),t=add(q,half);
  for(let m=0;m<12;m++){
   let z=sub(U,R(2*m+1,0,2));addSq(add(mul(a,t),mul(r,z)),sub(mul(r,t),mul(a,z)),1);
  }
 }
 const AX=[upright,tilted], cache=AX.map(A=>AX.map(B=>[...A,...B].map(axis=>[axis, add(sup(A,axis),sup(B,axis))])));
 let pairs=0,walls=0,tangencies=0,broad=0;
 for(let i=0;i<pset.length;i++){
 const u=pset[i],a=AX[u.t];for(let [dist,n] of [[u.x,upright[0]],[sub(W,u.x),upright[0]],[u.y,upright[1]],[sub(W,u.y),upright[1]]]){if(sg(sub(dist,sup(a,n)))<0)throw Error('wall '+i);walls++;}
 for(let j=0;j<i;j++){
 const v=pset[j];pairs++;
 if(u.xi[0]-v.xi[1]>sqrt2Hi||v.xi[0]-u.xi[1]>sqrt2Hi||u.yi[0]-v.yi[1]>sqrt2Hi||v.yi[0]-u.yi[1]>sqrt2Hi){broad++;continue;}
 const delta=[sub(u.x,v.x),sub(u.y,v.y)],g=cache[u.t][v.t].map(([n,k])=>sg(sub(abs(dot(delta,n)),k)));
 if(g.every(x=>x<0))throw Error('pair '+i+' '+j);tangencies+=g.every(x=>x<=0);
 }
 }
 return {n:pset.length,pairs,walls,broad,tangencies,W:num(W),tilts:pset.filter(s=>s.t).length};
}
console.log(JSON.stringify(exactVariableCarrier668(),null,2));
