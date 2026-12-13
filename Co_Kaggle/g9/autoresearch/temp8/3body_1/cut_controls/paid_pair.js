function exactLow(bMicro=126500,Pstep=10000000n,Mstep=20000000n){
const D=1000000000000n,O=D;
function root(n){if(n<2n)return n;let a=1n<<BigInt(Math.ceil(n.toString(2).length/2)); for(;;){let x=(a+n/a)/2n;if(x>=a)return a;a=x;}}
const up=(n,d)=>(n+d-1n)/d, mulL=(a,b)=>a*b/D,mulU=(a,b)=>up(a*b,D);
const rL=root(2n*D*D),rU=rL+1n,qU=up(rU*BigInt(bMicro),1000000n),zU=up(5n*rU,2n)-7n*D/2n;
const min=(a,b)=>a<b?a:b,max=(a,b)=>a>b?a:b;
let tested=0,worst=-O;
for(let pL=1380000000000n;pL<rU;pL+=Pstep){
 let pU=min(rU,pL+Pstep),eL=(D+pU-mulU(pU,pU))/2n-zU,
 csL=(mulL(pL,pL)-D)/2n;
 if(eL>=qU)continue;
 let A=root(2n*D*D-pL*pL)+1n;
 for(let mL=eL;mL<qU;mL+=Mstep){
  let mU=min(qU,mL+Mstep),T=D+2n*qU-mL,dlU=up((mU-eL)*D,csL),Cb=D+dlU, cosL=D*D/Cb,cosU=up(D*D,Cb),sinU=root(D*D-cosL*cosL)+1n;
  let v=sinU*T<cosL*mU?mulU(T,cosU)+mulU(mU,sinU):root(T*T+mU*mU)+1n;
  let supportL=(D+mulL(pL,cosL)-mulU(A,sinU))/2n;
  if(v-supportL>worst)worst=v-supportL;
  tested++;
 }
}
return {bMicro,tested,worst:Number(worst)/1e12};
}

function exactPairCounter(){
 const Q=(n,d=1n)=>[BigInt(n),BigInt(d)],add=([a,b],[c,d])=>[a*d+c*b,b*d],neg=([a,b])=>[-a,b],sub=(a,b)=>add(a,neg(b)),mul=([a,b],[c,d])=>[a*c,b*d],div=([a,b],[c,d])=>[a*d,b*c],abs=([a,b])=>[a<0n?-a:a,b],lt=(a,b)=>sub(a,b)[0]<0n,min=(a,b)=>lt(a,b)?a:b,val=([a,b])=>Number(a)/Number(b);
 const unit=t=>{let u=Q(t,1000000),v=mul(u,u),D=add(Q(1),v);return [div(sub(Q(1),v),D),div(mul(Q(2),u),D)];};
 let a=unit(-379864),b=unit(-74313),tr=([x,y])=>[neg(y),x],g=tr(b),dot=(u,v)=>add(mul(u[0],v[0]),mul(u[1],v[1])),m=Q(1796,10000),dif=[m,add(Q(1),m)];
 let gap=sub(abs(dot(dif,g)),mul(Q(1,2),add(Q(1),add(abs(dot(a,g)),abs(dot(tr(a),g))))));
 if(!lt(Q(1279485396n,1000000000000n),gap))throw Error("separation");
 let d=Q(127,1000);if(lt(mul(Q(2),mul(d,d)),mul(m,m)))throw Error("movement cap");
 let sqrt2Lo=Q(1414213562373n,1000000000000n);if(!lt(mul(sqrt2Lo,sqrt2Lo),Q(2)))throw Error("root bound");
 let cutLo=mul(Q(5,2),sqrt2Lo),chord=([v,w],x)=>{
 const c=abs(v),s=abs(w),z=sub(cutLo,x);
 return min(div(Q(1),lt(c,s)?s:c),div(sub(add(c,s),mul(Q(2),z)),mul(Q(2),mul(c,s))));
 };
 let upper=add(chord(a,sub(Q(7,2),m)),chord(b,Q(7,2)));
 if(!lt(upper,Q(1999515724,1000000000)))throw Error("chord sum");
 return {b:.127,separating_gap:val(gap),paired_chord_upper_bound:val(upper),certified_chord_below:1.999515724};
}
console.log(JSON.stringify({plateau:exactLow(126550),countercontrol:exactPairCounter()},null,2));
