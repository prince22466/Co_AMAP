function exact19(){
const ar=(a,b)=>a+b,ib=(x)=>BigInt(x),dot=(x,y,a,b)=>add(mul(x,a),mul(y,b)),S=10n**25n;
const down=(a,b)=>a>=0n?a/b:-((-a+b-1n)/b),up=(a,b)=>-down(-a,b);
const K=(n,d=1)=>[down(ib(n)*S,ib(d)),up(ib(n)*S,ib(d))],add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-b,-a],sub=(a,b)=>add(a,neg(b));
function mul([a,b],[c,d]){let z=[a*c,a*d,b*c,b*d].sort((x,y)=>x<y?-1:x>y?1:0);return[down(z[0],S),up(z[3],S)]}
function recip([a,b]){if(a<=0n)throw Error("denom");return[down(S*S,b),up(S*S,a)]}
function sqrtInt(n){let low=0n,high=(ib(n)+1n)*S;while(high-low>1n){const m=(high+low)>>1n;if(m*m<=ib(n)*S*S)low=m;else high=m}return[low,high]}
function abs([a,b]){return a>=0n?[a,b]:b<=0n?[-b,-a]:[0n,-a>b?-a:b]}
const d=mul(sqrtInt(2),K(1,2)),R=mul(sqrtInt(2501),K(1,50)),D=K(1,50),C=K(697,50000);
const M=([a,b],[c,d])=>[a+c,b+d],N=([a,b])=>[-a,-b],B=(a,b)=>M(a,N(b)),half=([a,b])=>[a/2,b/2];
function sgn([a,b]){return !a?Math.sign(b):!b||a*b>0?Math.sign(a):a*a>2*b*b?Math.sign(a):Math.sign(b)}
const aq=x=>sgn(x)<0?N(x):x,qp=([a,b])=>add(K(a,12),mul(K(b,12),sqrtInt(2)));
let W=[36,16],p=[];
for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)p.push([[12*i+6,0],[12*j+6,0],0]);
for(let i=0;i<2;i++)for(let j=0;j<2-i;j++)p.push([B(W,[12*i+6,0]),B(W,[12*j+6,0]),0]);
p.push([[6,0],B(W,[6,0]),0],[B(W,[6,0]),[6,0],0]);
for(let r of [1,2])for(let e of [-1,1])for(let f of [-1,1]){
 const U=M(r===1?[48,12]:[36,20],[0,6*e]),V=r===1?[-12*f,-10*f]:[-12*f,2*f];
 p.push([half(B(U,V)),half(M(U,V)),1,r===1&&e===1&&f===1]);
}
let wallCount=0,pairs=0,tangencies=0;
for(let i=0;i<p.length;i++){
 const [x,y,t]=p[i],e=t?[0,6]:[6,0];
 for(let z of [x,y,B(W,x),B(W,y)]){if(sgn(B(z,e))<0)throw Error("baseline wall");wallCount++;}
 for(let j=0;j<i;j++){
 const [a,b,u]=p[j],dx=B(x,a),dy=B(y,b),v1=t!==u?[6,6]:[12,0],v2=t!==u?[12,6]:[0,12];
 let q=[...(t===0||u===0?[B(aq(dx),v1),B(aq(dy),v1)]:[]),...(t||u?[B(aq(M(dx,dy)),v2),B(aq(B(dx,dy)),v2)]:[])].map(sgn);
 if(q.every(x=>x<0))throw Error("baseline pair");if(q.every(x=>x<=0))tangencies++;pairs++;
 }}
const qi=p.findIndex(x=>x[3]),[a,b]=p[qi],x=add(qp(a),mul(K(1,2),add(C,D))),y=add(qp(b),mul(K(1,2),sub(C,D)));
const u=mul(d,mul(add(K(1),D),recip(R))),v=mul(d,mul(sub(K(1),D),recip(R))),hw=mul(K(1,2),add(u,v)),w=qp(W);
let min=1n*S,cl=1n*S,oldOnly=0;
for(let z of [x,y,sub(w,x),sub(w,y)]){let g=sub(z,hw)[0];if(g<0n)throw Error("new wall");if(g<min)min=g;}
for(let j=0;j<p.length;j++)if(j!==qi){
 const [a,b,t]=p[j],c=t?d:K(1),s=t?d:K(0),dx=sub(x,qp(a)),dy=sub(y,qp(b));
 const gaps=[[u,v,c,s],[neg(v),u,c,s],[c,s,u,v],[neg(s),c,u,v]].map(([X,Y,C,S])=>sub(abs(dot(dx,dy,X,Y)),mul(K(1,2),add(K(1),add(abs(dot(X,Y,C,S)),abs(dot(X,Y,neg(S),C)))))));
 const g=gaps.map(x=>x[0]).reduce((a,b)=>a>b?a:b);if(g<=0n)throw Error(`new pair ${j}`);if(g<min)min=g;
 if(j===qi-2){
 if(gaps[0][0]<=0n||gaps.slice(1).some(x=>x[1]>=0n))throw Error("owner did not switch");
 cl=gaps[0][0];oldOnly++;
 }
}
if(!oldOnly)throw Error("no owner witness");
return {count:p.length,baselinePairs:pairs,baselineWalls:wallCount,tangencies,changedPairs:18,changedWalls:4,newLowerMin:Number(min)/Number(S),switchedPairLowerGap:Number(cl)/Number(S)};
}
console.log(JSON.stringify(exact19(),null,2));
