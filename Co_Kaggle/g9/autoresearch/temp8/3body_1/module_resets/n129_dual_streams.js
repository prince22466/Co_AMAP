/*
Source-free opposed Q(sqrt(7)) terminal streams, exact126.
W=11+(sqrt(7)-1)/2=11.8228756555323; SW T10 and NE T9 give100
upright. Each side pays 11 obliques along two opposed tangential
streams and two terminal U. Identical mirrored paid halves yield
126, checked by all 7,875 pair and 504 wall predicates. Wider than
S13 n126 and three short of proposed n129.

Scoped bound if each side keeps its two end U, and lower/upper stream
occupants stay sorted on adjacent occupied j=1..5 ranks with normal
changes at most .5, first and last on ranks1/5: define
delta=(sqrt(7)-1)/2, r=(1+delta)/2, P=delta+.5.
First lower tangent relative to first C >= (r-.75)/P, first upper≥.5.
For the final C5, lower a5<=0: if a5>0 walls give a5<=1.049, and against
the upper end U none of |dx|<=1.118, |dy|<=.477, |dz|<=1, or
|dn|=.5 reaches the necessary .5+P/2=1.1614. Last upper b5<=1-(.5+P/2)
from the second terminal U (world x/y alternatives fail throughout
b5>-.16144 up to its wall .597). Thus available tangent spans
4P-(r-.75)/P and 4P+1-(.5+P/2)-.5 allow at most six lower and five
upper by unit longitudinal separation under the stated streams.
Together with two U, max13 per half, as achieved. This is not a
general n129 bound for new bearings, endpoints or cross-host registers.
No fit or score.
*/
function exactN129DualStreams(){
const A=4n,D=128n,add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+7n*b*d,a*d+b*c],dv=([a,b],n)=>{if(a%n||b%n)throw Error('division');return[a/n,b/n];};
function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>7n*b*b)?sign(a):sign(b);}
const abs=x=>sg(x)<0?m(x,-1n):x,z=[0n,0n],ax=[[ [A,0n],z],[z,[A,0n]]],dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),sup=(axes,n)=>add(abs(dot(axes[0],n)),abs(dot(axes[1],n)));

const delta=[-64n,64n],W=add([1408n,0n],delta),H=W,z0=[0n,0n],p=[],r=[1n,1n],q=[-1n,1n],ang=[[r,m(q,-1n)],[q,r]],centerSwap=ang.map(([a,b])=>[b,a]);
for(let [reflect,n] of [[false,10],[true,9]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
 let x=[D*BigInt(i)+64n,0n],y=[D*BigInt(j)+64n,0n];if(reflect){x=sub(W,x);y=sub(W,y);}p.push([[x,y],ax]);
}
const lam=add(delta,[-64n,0n]),small=[16n,0n],one=[D,0n],half=[64n,0n];
let lowers=[[small],[sub(small,lam)],[sub(small,m(lam,2n)),sub(add(one,small),m(lam,2n))],[sub(add(one,small),m(lam,3n))],[sub(add(one,small),m(lam,4n))]];
let uppers=[half,sub(half,lam),sub(half,m(lam,2n)),lowers[3][0],lowers[4][0]];
function pair(x,y,a,b){p.push([[x,y],a],[[y,x],b]);}
for(let j=1;j<=5;j++){
 const Cx=[BigInt(5+j)*D,0n],Cy=[BigInt(6-j)*D,0n];
 for(let [nt,Z] of [...lowers[j-1].map(T=>[half,T]),[[192n,0n],uppers[j-1]]]){
   const x=add(Cx,dv(add(mul(nt,q),mul(Z,r)),A)),y=add(Cy,dv(sub(mul(nt,r),mul(Z,q)),A));pair(x,y,ang,centerSwap);
 }
}
for(let y of [[64n,0n],[192n,0n]])pair(sub(W,half),y,ax,ax);
let pairs=0,walls=0,tangent=0,touch=0;
for(let i=0;i<p.length;i++){
 const [[x,y],a]=p[i];for(let [v,n] of [[x,ax[0]],[sub(W,x),ax[0]],[y,ax[1]],[sub(H,y),ax[1]]]){
 const g=sg(sub(m(v,2n*A*A),m(sup(a,n),D)));if(g<0)throw Error('wall '+i);touch+=g===0;walls++;}
 for(let j=0;j<i;j++){
 const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];const g=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(sup(a,n),sup(b,n)),D))));
 if(g.every(x=>x<0))throw Error('pair '+i+' '+j);tangent+=g.every(x=>x<=0);pairs++;
 }
}
 return {n:p.length,W:(Number(W[0])+Math.sqrt(7)*Number(W[1]))/Number(D),pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN129DualStreams(),null,2));
