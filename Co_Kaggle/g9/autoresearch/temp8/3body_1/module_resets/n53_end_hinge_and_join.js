/*
Source-free rectangular end-hinge and mirrored joined control.
delta=(sqrt(7)-1)/2, c=(1+delta)/2, s=delta/2.
Exact 14 in (3+delta)×(4+delta), 10 upright and four tilted.
The two simultaneous terminal substitutions remove the old parity
shortfall and pay all four oriented pieces. 91 pair and56 wall checks.

Place one such room SW; place its transpose at (3,4), and fill NW 3x3
and SE 4x4 upright wings. Nominal53 would overlap upright corners.
Omit SW upper-right U only, giving exact52 at W=7+delta, 1,326 pair
and 208 wall checks. Wider than S13 for 52. This is a true physical
join, but not a candidate 53. Additional reflected-room state exposes
a horizontal slot yet adjacent supporting uprights demand incompatible
vertical offsets. Proposed released three-square diagonal relay fails:
center diamond conflicts with left-top retained U and southwest diamond
hits its north cap. Repositioning one without the other is not a paid
return. Scope only these registered joins, not all n53. No fit or score.
*/
function exactN53Room(){
const A=4n,D=16n,add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+7n*b*d,a*d+b*c],dv=([a,b],n)=>{if(a%n||b%n)throw Error('division');return[a/n,b/n];};
function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>7n*b*b)?sign(a):sign(b);}
const abs=x=>sg(x)<0?m(x,-1n):x,z=[0n,0n],ax=[[ [A,0n],z],[z,[A,0n]]],dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),sup=(axes,n)=>add(abs(dot(axes[0],n)),abs(dot(axes[1],n)));
const delta=[-8n,8n],W=add([48n,0n],delta),H=add([64n,0n],delta),p=[],c=[1n,1n],s=[-1n,1n],angled=[[c,m(s,-1n)],[s,c]],t=[-8n,12n];
for(let [x,y,a,b] of [[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,2,0,1],[0,3,0,1],[2,0,1,0],[2,1,1,0],[2,2,1,1],[2,3,1,1],[1,3,1,1]])p.push([[add([D*BigInt(x)+8n,0n],m(delta,BigInt(a))),add([D*BigInt(y)+8n,0n],m(delta,BigInt(b)))],ax]);
for(let [T,n] of [[t,z],[t,[16n,0n]],[add(t,[16n,0n]),[-8n,0n]],[add(t,[16n,0n]),[8n,0n]]]){
 let x=dv(add(mul(T,c),mul(n,s)),A),y=add([48n,0n],dv(sub(mul(n,c),mul(T,s)),A));p.push([[x,y],angled]);
}
let pairs=0,walls=0,tangent=0,touch=0;
for(let i=0;i<p.length;i++){
 const [[x,y],a]=p[i];for(let [v,n] of [[x,ax[0]],[sub(W,x),ax[0]],[y,ax[1]],[sub(H,y),ax[1]]]){
 const g=sg(sub(m(v,2n*A*A),m(sup(a,n),D)));if(g<0)throw Error('wall '+i);touch+=g===0;walls++;}
 for(let j=0;j<i;j++){
 const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];const g=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(sup(a,n),sup(b,n)),D))));
 if(g.every(x=>x<0))throw Error('pair '+i+' '+j);tangent+=g.every(x=>x<=0);pairs++;
 }
}
return {n:p.length,W:(Number(W[0])+Math.sqrt(7)*Number(W[1]))/Number(D),H:(Number(H[0])+Math.sqrt(7)*Number(H[1]))/Number(D),pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN53Room(),null,2));

function exactN53Joined(){
const A=4n,D=16n,add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+7n*b*d,a*d+b*c],dv=([a,b],n)=>{if(a%n||b%n)throw Error('division');return[a/n,b/n];};
function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>7n*b*b)?sign(a):sign(b);}
const abs=x=>sg(x)<0?m(x,-1n):x,z=[0n,0n],ax=[[ [A,0n],z],[z,[A,0n]]],dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),sup=(axes,n)=>add(abs(dot(axes[0],n)),abs(dot(axes[1],n)));
const delta=[-8n,8n],W=add([112n,0n],delta),H=W,p=[],c=[1n,1n],s=[-1n,1n],angled=[[c,m(s,-1n)],[s,c]],t=[-8n,12n];
for(let [x,y,a,b] of [[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,2,0,1],[0,3,0,1],[2,0,1,0],[2,1,1,0],[2,2,1,1],[2,3,1,1],[1,3,1,1]])p.push([[add([D*BigInt(x)+8n,0n],m(delta,BigInt(a))),add([D*BigInt(y)+8n,0n],m(delta,BigInt(b)))],ax]);
for(let [T,n] of [[t,z],[t,[16n,0n]],[add(t,[16n,0n]),[-8n,0n]],[add(t,[16n,0n]),[8n,0n]]]){
 let x=dv(add(mul(T,c),mul(n,s)),A),y=add([48n,0n],dv(sub(mul(n,c),mul(T,s)),A));p.push([[x,y],angled]);
}
const R=p.splice(0);for(let i=0;i<R.length;i++){let [[x,y],a]=R[i];if(i!==8)p.push(R[i]);p.push([[add([48n,0n],y),add([64n,0n],x)],a.map(([r,s])=>[s,r])]);}
for(let i=0n;i<3n;i++)for(let j=0n;j<3n;j++)p.push([[[8n+i*D,0n],add([72n+j*D,0n],delta)],ax]);
for(let i=0n;i<4n;i++)for(let j=0n;j<4n;j++)p.push([[add([56n+i*D,0n],delta),[8n+j*D,0n]],ax]);
let pairs=0,walls=0,tangent=0,touch=0;
for(let i=0;i<p.length;i++){
 const [[x,y],a]=p[i];for(let [v,n] of [[x,ax[0]],[sub(W,x),ax[0]],[y,ax[1]],[sub(H,y),ax[1]]]){
 const g=sg(sub(m(v,2n*A*A),m(sup(a,n),D)));if(g<0)throw Error('wall '+i);touch+=g===0;walls++;}
 for(let j=0;j<i;j++){
 const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];const g=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(sup(a,n),sup(b,n)),D))));
 if(g.every(x=>x<0))throw Error('pair '+i+' '+j);tangent+=g.every(x=>x<=0);pairs++;
 }
}
return {n:p.length,W:(Number(W[0])+Math.sqrt(7)*Number(W[1]))/Number(D),H:(Number(H[0])+Math.sqrt(7)*Number(H[1]))/Number(D),pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN53Joined(),null,2));
