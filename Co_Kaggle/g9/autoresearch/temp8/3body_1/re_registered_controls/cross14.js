function cross(){
const Q=(n,d=1n)=>[BigInt(n),BigInt(d)],add=([n,d],[m,e])=>[n*e+m*d,d*e],mul=([n,d],[m,e])=>[n*m,d*e],neg=([n,d])=>[-n,d],sub=(a,b)=>add(a,neg(b)),div=([n,d],[m,e])=>[n*e,d*m],abs=([n,d])=>[n<0n?-n:n,d],half=Q(1,2),z=Q(0),one=Q(1),h=Q(9,10),W=Q(49,10),H=Q(39,10);
function g(x,y,z){let c=Q(x,z),s=Q(y,z);return {c,s,r:div(sub(one,mul(s,h)),c),l:div(sub(one,mul(c,h)),s),X:sub(mul(half,add(c,s)),mul(h,mul(c,s))),Y:add(mul(half,sub(s,c)),mul(h,mul(c,c)))};}
let f=g(5,12,13),s=g(8,15,17),bx=[[z,f.l,h,h],[z,f.r,sub(h,s.r),h],[z,z,sub(h,s.l),h]],by=[[z,z,z,z],[h,h,z,z],[h,h,h,h]],p=[];
for(let j=0;j<3;j++)for(let i=0;i<4;i++)p.push([add(Q(2*i+1,2),bx[j][i]),add(Q(2*j+1,2),by[j][i]),one,z]);
p.push([add(one,f.X),add(one,f.Y),f.c,f.s],[sub(sub(W,one),s.X),sub(sub(H,one),s.Y),s.c,s.s]);
let dot=(x,y,a,b)=>add(mul(x,a),mul(y,b)),tangent=0,pairs=0,touch=0;
for(let i=0;i<p.length;i++){
 let[x,y,c,s]=p[i],extent=mul(half,add(c,s));
 for(let d of [x,y,sub(W,x),sub(H,y)]){let a=sub(d,extent);if(a[0]<0n)throw Error('wall');if(!a[0])touch++;}
 for(let j=0;j<i;j++){
  const [u,v,a,b]=p[j],dx=sub(x,u),dy=sub(y,v);
  let gaps=[[c,s,a,b],[neg(s),c,a,b],[a,b,c,s],[neg(b),a,c,s]].map(([X,Y,C,S])=>sub(abs(dot(dx,dy,X,Y)),mul(half,add(one,add(abs(dot(X,Y,C,S)),abs(dot(X,Y,neg(S),C))))))[0]);
  if(gaps.every(x=>x<0n))throw Error(`collision ${i} ${j}`);if(gaps.every(x=>x<=0n))tangent++;pairs++;
 }
}
return {count:p.length,pairs,tangent,touch};
}
console.log(JSON.stringify(cross(),null,2));
