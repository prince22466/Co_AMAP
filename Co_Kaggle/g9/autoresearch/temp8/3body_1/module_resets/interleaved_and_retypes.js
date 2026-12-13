/*
Generated controls: interleaved quincunx patches, rational n37 retypes.

For m Cartesian 2x2 groups + one diagonal unit each, X and Y pressure
thresholds imply each pair of successive active rank regimes needs a
crossing escape. Ordering the patches by x, each y-rank gap has at least
one same-sign x-gap crossing; a free row or column can pay only one such
unique threshold crossing. With k^2 full upright host, need at least m-1
unused row/column roles, so k>=ceil((5m-1)/2). The explicit alternating
reset achieves equality at h=1/sqrt(2).

For h<=.790 with a completely saturated k^2 upright host, the generic
marker grid forces offsets in [0,h] with one fixed label per upright.
An arbitrary extra center must be at least rho=sqrt(.25-h^2/4) from
each coordinate marker union, by its incircle and independent phases.
Its nearest four upright host labels must have outward threshold signs:
one inward coordinate lets its incircle touch that host because
(h/2-rho)^2+(h-rho)^2 <.25 at .790 and below in the nonempty box.
Extras sharing a row/column therefore must occupy the same gap labels,
impossible by diameter of the narrow center box. Thus n85 cannot use
81 uprights + four arbitrary extras through 9.790. This is not a bound
once any of the 81 is removed. Repeated exact construction ties or loses
to S13 (n5,27,52,104,149,231,296,408,493 ties; n635,740,912 lose).

n228 three full-lobe diagnostic, no full control. At proposed W15.565 the
uncut offset-7 throat leaves obligatory upright markers between diagonal
faces at x+y=12.07107 and 13, narrower than projected width 2. In offset-8
return, a free tip in x>=x*=14.38908729652601 and |y-y0|<=2/sqrt(2)
lies within 1/sqrt(2) vertically of one of two retained diamonds.
If x<x*+1/sqrt(2) it cannot clear that neighbor even by incircle. Hence
W>=x*+1/sqrt(2)+.5=15.59619407771256 exceeds S13 n228 15.596043116631693.
Only these retained slots; .0064494 guarded chain remains hypothetical.

n37 exact rational controls reduce the bulk orientation from 45 degrees to
c=171/221,s=140/221. All upright wall ranks at W6.659; retype under load
four t1 perimeter ranks with c=1599/1601,s=80/1601 at W6.681. Both full-count,
666 pair and 148 wall checks. Neither beats S13 (6.598619609). The retype
explicitly changes old closed perimeter inventory, so can seed a separately
bounded information-only comparison; no score claimed.
*/
function exactN104Interleaved(M){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],z=[0,0];
 for(let mode=0;mode<1;mode++){
 const k=Math.ceil((5*M-1)/2),S=[96*k,48],p=[], X=Array(k),Y=Array(k),A=Array.from({length:M},(_,r)=>[2*r+Math.ceil(r/2),2*r+Math.floor(r/2)]);
 for(let r=0;r<A.length;r++){let [a,b]=A[r];X[b]=X[b+1]=a+1;Y[a]=Y[a+1]=b+1;if(r<A.length-1){if(r%2===0)Y[a+2]=b+2;else X[b+2]=a+2;}}
 for(let i=1;i<k;i++){if(X[i]===undefined)X[i]=X[i-1];if(Y[i]===undefined)Y[i]=Y[i-1];}
 for(let i=0;i<k;i++)for(let j=0;j<k;j++)p.push([add([96*i+48,0],i>=X[j]?d:z),add([96*j+48,0],j>=Y[i]?d:z),0]);
 for(let [x,y] of A)p.push([[(x+1)*96,24],[(y+1)*96,24],1]);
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
console.log(JSON.stringify(Array.from({length:12},(_,i)=>exactN104Interleaved(i+1)[0]),null,2));

function exactRetype37(){
 const A=221n*1601n,D=2000n*A,O=[A,0n],P=[0n,A],C=[171n*1601n,140n*1601n],T=[1599n*221n,80n*221n];
 const abs=x=>x<0n?-x:x, rot=([x,y])=>[-y,x], dot=([x,y],[a,b])=>x*a+y*b, add=([x,y],[a,b])=>[x+a,y+b], mul=([x,y],k)=>[x*k,y*k];
 return [[4659n,123n,0],[4681n,139n,1]].map(([l,tr,retype])=>{
 const L=l*D/1000n,tt=tr*D/1000n,S=L+2n*D,B=S/2n,e=D/2n,p=[];
 function put(c,u,v){for(let z=0;z<4;z++,c=rot(c),u=rot(u),v=rot(v))p.push([add(c,[B,B]),u,v]);}
 put([B-e,B-e],O,P);
 let h=L-4n*D;for(let j=0;j<4;j++){
  if(j===1&&retype){const g=D*(T[0]+T[1])/(2n*A);put([2n*D+h-g-L/2n,-D+g-L/2n],T,rot(T));}
  else {const x=e+BigInt(j)*D+(j?h:0n)-L/2n;put([x,-e-L/2n],O,P);}
 }
 let N=mul(C,D/A),V=rot(N);
 for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)p.push([add(add(mul(N,BigInt(i)),mul(V,BigInt(j))),[B,B]),C,rot(C)]);
 for(let j=0;j<2;j++)put(add(mul(N,-2n),mul(V,tt-BigInt(j)*D).map(x=>x/D)),C,rot(C));
 let pairs=0,walls=0,tangent=0;
 function sup([,u,v],n){return abs(dot(u,n))+abs(dot(v,n));}
 for(let i=0;i<p.length;i++){
  const R=p[i],[[x,y],u,v]=R;
  for(let [q,n] of [[x,O],[S-x,O],[y,P],[S-y,P]]){if(2n*q*A*A<D*sup(R,n))throw Error('wall '+i+' '+String(l));walls++;}
  for(let j=0;j<i;j++){
   const K=p[j],dd=add(R[0],mul(K[0],-1n)),g=[u,v,K[1],K[2]].map(n=>2n*A*abs(dot(dd,n))-D*(sup(R,n)+sup(K,n)));if(g.every(x=>x<0n))throw Error('collision '+i+' '+j+' '+String(l)+' '+g);if(g.every(x=>x<=0n))tangent++;pairs++;
  }
 }return {n:p.length,W:Number(S)/Number(D),pairs,walls,tangent,retype};
 });
}
console.log(JSON.stringify(exactRetype37(),null,2));
