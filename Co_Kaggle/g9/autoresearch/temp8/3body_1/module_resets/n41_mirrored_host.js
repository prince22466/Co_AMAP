/*
Source-free mirrored 3-4-5 panel junction at W=6+2/sqrt(5).
Two 14-piece panel diagrams overlap, so 14+14+9+4 is not physical.
Omit their two original overlapping upright corners, then the 39 retained
and transposed panels pass all 741 pair/156 wall tests. The two closest
tilted returns are SW T2 and NE-transposed T1. Keep all other 37 roles
fixed for the insertion question.

In the central exchange coordinates, L=1+delta,d=1/sqrt(5),delta=2d.
Free square [0,L]^2 with side portals: left x<0,y∈[0,delta], top y>L,
x∈[1,L], bottom x∈[d,delta], and right y∈[1,1+d]. No unit center can be in
a portal (full chord through a unit's center is >=1). Disk conditions give
x>=d/2,y>=d and corresponding reflected limits. Four cells cut by x=1
and y=delta individually have diameter <1, so a four-seat proposal needs
one per cell. The NW center can be written (.5+u,L-.5-v), u,v∈[0,.5].
SW with SE held needs x_SW<=L-d-sqrt(1-d²)<.554. If u<=v, the squared
distance NW to SW is bounded by
(.5-d/2+u)^2+(.5+d-u)^2<1 (convex max at endpoints). If u>v, reflect
across the matching diagonal for the opposite pair. Hence <=3 central
returns with those exact 37 roles held, not a proof of 40 attainable
and not a general n41 exclusion. The complete construction below pays
two exact returns for 39. Conditional n41 width would improve S13 by
.00503898; no such gain earned.
*/
function exactN41MirrorHost(){
 const D=1000n,div=(a,b)=>{if(a%b)throw Error('nonintegral coefficient');return a/b;};
 const add=([a,b],[c,d])=>[a+c,b+d], neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),mul=([a,b],[c,d])=>[div(a*c+5n*b*d,D),div(a*d+b*c,D)],half=([a,b])=>[div(a,2n),div(b,2n)];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>5n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,dot=(a,b)=>add(mul(a[0],b[0]),mul(a[1],b[1]));
 const O=[[D,0n],[0n,0n]],P=[[0n,0n],[D,0n]],U=[[0n,400n],[0n,-200n]],V=[[0n,200n],[0n,400n]];
 const S=[6000n,400n],H=S,p=[];
 const X=[[0,2,2,2],[0,1,1,2],[0,0,0,2]], Y=[[0,0,0,0],[2,2,0,0],[2,2,2,2]];
 for(let j=0;j<3;j++)for(let i=0;i<4;i++){
 let x=[BigInt(i)*D+500n,BigInt(X[j][i])*200n],y=[BigInt(j)*D+500n,BigInt(Y[j][i])*200n];
 if(i!==3||j!==2)p.push([[x,y],O,P]);
 if(i!==0||j!==0)p.push([[add([3000n,0n],y),add([2000n,0n],x)],O,P]);
 }
 for(let [x,y] of [[[1000n,220n],[1000n,140n]],[[3000n,180n],[2000n,260n]]])p.push([[x,y],U,V],[[add([3000n,0n],y),add([2000n,0n],x)],[U[1],U[0]],[V[1],V[0]]]);
 for(let i=0n;i<3n;i++)for(let j=0n;j<3n;j++)p.push([[[500n+i*D,0n],[3500n+j*D,400n]],O,P]);
 for(let i=0n;i<2n;i++)for(let j=0n;j<2n;j++)p.push([[[4500n+i*D,400n],[500n+j*D,0n]],O,P]);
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
console.log(JSON.stringify(exactN41MirrorHost(),null,2));
