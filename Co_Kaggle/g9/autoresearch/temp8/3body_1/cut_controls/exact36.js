function exact36(){
const M=4000n*10001n,A=(a,b)=>[a,b],plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b)),double=([a,b])=>[2n*a,2n*b],mul=([a,b],[c,d])=>[a*c+2n*b*d,a*d+b*c];
function sg([a,b]){let f=x=>x<0n?-1:x>0n?1:0;return a===0n?f(b):b===0n||a*b>0n?f(a):a*a>2n*b*b?f(a):f(b);}
const abs=x=>sg(x)<0?neg(x):x,mult=(a,b)=>M*a/b,K=(a,b=1n)=>A(mult(a,b),0n),d=A(0n,M/2n),one=K(1n),zero=K(0n),W=K(13631n,2000n),H=K(13631n,4000n),a=sub(H,K(2n)),C=K(9999n,10001n),S=K(200n,10001n);
const p=sub(a,A(0n,mult(9999n,20002n))),z=sub(plus(H,p),A(0n,M+mult(10199n,20002n))),c=A(0n,mult(10199n,20002n)),s=A(0n,mult(9799n,20002n)),pts=[];
const rot=(x,y,j)=>[[x,y],[neg(y),x],[neg(x),neg(y)],[y,neg(x)]][j],sc=(x,s)=>s===1?x:neg(x);
for(let i=0;i<2;i++)for(let j=0;j<2;j++)for(let m of [-1,1])for(let n of [-1,1])pts.push([sc(sub(H,K(BigInt(2*i+1),2n)),m),sc(sub(H,K(BigInt(2*j+1),2n)),n),one,zero]);
for(let m of [-1,1])pts.push([sc(d,m),zero,d,d],[zero,sc(d,m),d,d]);
for(let j=0;j<4;j++)for(let q of [-1,1]){
 pts.push([...rot(sc(sub(a,K(1n,2n)),q),sub(K(1n,2n),H),j),one,zero]);
 pts.push([...rot(sc(p,q),sub(z,H),j),c,s]);
}
let pairs=0,touch=0,tangent=0,walls=0;
const dot=(x,y,a,b)=>plus(mul(x,a),mul(y,b));
for(let i=0;i<pts.length;i++){
 const [x,y,a,b]=pts[i],e=plus(a,b);
 for(let z of [x,y,neg(x),neg(y)]){const g=sg(sub(double(sub(H,z)),e));if(g<0)throw Error(`wall ${i}`);if(!g)touch++;walls++;}
 for(let j=0;j<i;j++){
  const [u,v,c,s]=pts[j],dx=sub(x,u),dy=sub(y,v);
  const gs=[[a,b,c,s],[neg(b),a,c,s],[c,s,a,b],[neg(s),c,a,b]].map(([X,Y,C,S])=>sg(sub(double(abs(dot(dx,dy,X,Y))),plus(A(M*M,0n),plus(abs(dot(X,Y,C,S)),abs(dot(X,Y,neg(S),C)))))));
  if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
 }
}
return {count:pts.length,W:6.8155,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exact36(),null,2));
