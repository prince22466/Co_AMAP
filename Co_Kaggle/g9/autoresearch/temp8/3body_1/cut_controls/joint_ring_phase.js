/*
Same physical count, different actual common-phase cut credits. Source-free
controls at W=8, two eight-unit 3x3 center-vacancy rings at bearing
c=(4+sqrt(2))/6, s=(4-sqrt(2))/6. Fix A=(2,2), B=(6,2+dy), and add each
non-conflicting upright on the one-unit grid. Exact layout verification at
dy=0 and dy=.5 returns 48 in both, 1128 native SAT pair checks and 192 walls
each. Opposite outcomes in supporting proof do not imply opposite outcomes
in legal count; upright rows do change.

Joint chord credit with one common phase equals maximum of a periodic
piecewise-linear sum. Four events per tilted unit suffice (64 all events),
and restricted phase domains should also check their endpoints. At dy=0
both axes give 1.281508964. At dy=.5 only x remains equal, y drops to
.277303642. Adding isolated optimistic maxima on the shifted register
overstates y saving by 1.004205322. Exact event comparison within this
fixed same-angle register, not general if phase/bearing changes. No
score-qualified candidate: even the simple upright grid fits 64 here.
*/
function exactRingLayouts(){
 const D=24n,A=6n,Z=[0n,0n],add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+2n*b*d,a*d+b*c];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>2n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?m(x,-1n):x, dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d));
 const aU=[[[A,0n],Z],[Z,[A,0n]]],aR=[[[4n,1n],[4n,-1n]],[[-4n,1n],[4n,1n]]],S=[8n*D,0n];
 const support=(axes,n)=>add(abs(dot(axes[0],n)),abs(dot(axes[1],n)));
 const gap=([[x,y],a],[[u,v],b])=>{
   const dd=[sub(x,u),sub(y,v)];
   return Math.max(...[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(support(a,n),support(b,n)),D)))));
 };
 return [0n,1n].map(z=>{
  let p=[];
  for(let f=0n;f<2n;f++)for(let i=-1n;i<=1n;i++)for(let j=-1n;j<=1n;j++)if(i||j){
   const x=add([(2n+4n*f)*D,0n],m(add(m(aR[0][0],i),m(aR[1][0],j)),D/A));
   const y=add([2n*D+f*z*D/2n,0n],m(add(m(aR[0][1],i),m(aR[1][1],j)),D/A));
   p.push([[x,y],aR]);
  }
  let rows=[];
  for(let j=0n;j<8n;j++){let count=0;for(let i=0n;i<8n;i++){
   let x=[i*D+D/2n,0n],y=[j*D+D/2n,0n],e=[[x,y],aU];
   if(p.every(t=>gap(t,e)>=0)){p.push(e);count++;}
  }rows.push(count);}
  let walls=0,pairs=0,tangencies=0;
  for(let i=0;i<p.length;i++){
   const [[x,y],a]=p[i];
   for(let [v,n] of [[x,aU[0]],[sub(S,x),aU[0]],[y,aU[1]],[sub(S,y),aU[1]]]){if(sg(sub(m(v,2n*A*A),m(support(a,n),D)))<0)throw Error('wall');walls++;}
   for(let j=0;j<i;j++){let b=gap(p[i],p[j]);if(b<0)throw Error('overlap');tangencies+=(b===0);pairs++;}
  }
  return {shift:Number(z)/2,n:p.length,pairs,walls,tangencies,rows};
 });
}
console.log(JSON.stringify(exactRingLayouts(),null,2));

function exactRing(dxN=4,dxD=1,dyN=0,dyD=1){
 const f=(a,b=0,d=1)=>[BigInt(a),BigInt(b),BigInt(d)],gcd=(a,b)=>{if(a<0n)a=-a;if(b<0n)b=-b;while(b)[a,b]=[b,a%b];return a;};
 function red(a,b,d){if(d<0n){a=-a;b=-b;d=-d;}let h=gcd(gcd(a,b),d);return [a/h,b/h,d/h];}
 const add=([a,b,d],[u,v,e])=>red(a*e+u*d,b*e+v*d,d*e),neg=([a,b,d])=>[-a,-b,d],sub=(x,y)=>add(x,neg(y)),mul=([a,b,d],[u,v,e])=>red(a*u+2n*b*v,a*v+b*u,d*e),div=(x,[a,b,d])=>mul(x,red(a*d,-b*d,a*a-2n*b*b));
 function sign([a,b]){if(!a)return b>0n?1:b<0n?-1:0;if(!b||a*b>0n)return a>0n?1:-1;return (a*a>2n*b*b)===(a>0n)?1:-1;}
 const abs=(x)=>sign(x)<0?neg(x):x,min=(x,y)=>sign(sub(x,y))>0?y:x,max=(x,y)=>sign(sub(x,y))>0?x:y,num=([a,b,d])=>(Number(a)+Math.SQRT2*Number(b))/Number(d);
 const c=f(4,1,6),s=f(4,-1,6),P=f(2,0,3),R=f(0,1,6),den=mul(c,s),H=div(f(1),c),one=f(1),zero=f(0),dX=f(dxN,0,dxD),dY=f(dyN,0,dyD);
 let X=[],Y=[];for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)if(i||j){let x=sub(mul(c,f(i)),mul(s,f(j))),y=add(mul(s,f(i)),mul(c,f(j)));X.push(x,add(x,dX));Y.push(y,add(y,dY));}
 function axis(ids){let phases=ids.flatMap(x=>[add(x,P),sub(x,P),add(x,R),sub(x,R)]),best=f(-99),at;
 for(let p of phases){let debt=f(ids.length);for(let a of ids){let z=abs(sub(sub(p,a),f(Math.round(num(sub(p,a))))));if(sign(sub(z,f(1,0,2)))>0)throw Error("phase fold");let L=max(zero,min(H,div(sub(P,z),den))),K=max(zero,min(H,div(add(sub(P,one),z),den)));debt=sub(debt,add(L,K));}
 if(sign(sub(debt,best))>0){best=debt;at=p;}
 }return {exact:best.map(String),debt:num(best),phase:num(at),events:phases.length};}
 return [axis(X),axis(Y)];
}
console.log(exactRing(4,1,0,1), exactRing(4,1,1,2));

console.log(exactRing(4,1,1,8),exactRing(4,1,1,4));
