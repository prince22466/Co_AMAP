/*
Exact n52 vacancy transport and two-insert rational motif. Source-free.

n52 states A, B and C all keep 49 upright and 3 rotated. A and B have a paid
3x2 double insert; B changes the remote single insert; C splits the double
owner while paying new row/column roles. Modes 0,1,2 at 7+4d/3; mode 3 at 7+d.
All four states pass exact SAT; mode 3 ties S13, not a score gain. At W7.690,
with 48 upright units the unique uncovered marker index has separate
functions I(p) and J(r). If I shifts, the one unit crossing its column
boundary forces J constant by opposite monotonicity. The extras then occupy
a common row strip. On its midpoint they each take at least 4d-1-2h with
h=.690 and d=1/sqrt(2), while at most 1+h remains after 6 upright spacings.
Four extras cannot fit there. The corresponding 49-U case leaves no marker
row at all. Any hard52 at this gate needs 5+ nonuprights, not a general cap.

The rational motif fits 14 in (4+2/sqrt(5)) x (3+2/sqrt(5)), 12 upright plus
two same-bearing corner inserts, versus 12 grid. At this exact slack and
with all k^2 upright units in a square, a shared row between distinct faults
forces complementary reaches of at least sqrt(1-delta^2)=delta/2. Equality
forces the bearing, with a larger opposite chord; every tilt needs a private
row and a possibly shared row. Hence 3D <= 2k for this fully paid class. It
does not extend above this exact slack or to fewer upright units. No n29 or
n41 score-qualified physical layout. Both independently replayed below.
*/
function exactN52(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[];
 for(let mode=0;mode<4;mode++){
 const H=[0,32],d=[0,24],h=mode===3?d:H,S=add([336,0],h);
 const X=mode===0?[-1,-1,3,5,5,5,5]:mode===1?[-1,-1,3,4,5,6,6]:[3,3,2,1,1,6,6];
 const Y=mode===0?[1,1,1,3,4,4,4]:mode===1?[1,1,1,3,4,6,6]:[4,4,1,1,5,6,6];
 const p=[];
 for(let i=0;i<7;i++)for(let j=0;j<7;j++){
 let sx=X[j]<0?(i===0?[0,0]:i===1?hf(h):h):(i>=X[j]?h:[0,0]),sy=j>=Y[i]?h:[0,0];
 p.push([add([48*i+24,0],sx),add([48*j+24,0],sy),0]);
 }
 if(mode<2){p.push([add([48,8],[0,0]),add([48,0],hf(h)),1],[add([96,0],d),add([48,0],hf(h)),1]);}
 else p.push([add([48,0],hf(h)),add([192,0],hf(h)),1],[add([144,0],hf(h)),add([48,0],hf(h)),1]);
 const q=mode===0?[5,4]:[6,6];p.push([add([48*q[0],0],hf(h)),add([48*q[1],0],hf(h)),1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,24]:[24,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[24,24]:[48,0],v2=t!==f?[48,24]:[0,48];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }out.push({mode,n:p.length,W:7+h[1]*Math.sqrt(2)/48,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN52(),null,2));

function exactFourByThree(){
 const D=1000n,div=(a,b)=>{if(a%b)throw Error('nonintegral coefficient');return a/b;};
 const add=([a,b],[c,d])=>[a+c,b+d], neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),mul=([a,b],[c,d])=>[div(a*c+5n*b*d,D),div(a*d+b*c,D)],half=([a,b])=>[div(a,2n),div(b,2n)];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>5n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,dot=(a,b)=>add(mul(a[0],b[0]),mul(a[1],b[1]));
 const O=[[D,0n],[0n,0n]],P=[[0n,0n],[D,0n]],U=[[0n,400n],[0n,-200n]],V=[[0n,200n],[0n,400n]];
 const S=[4000n,400n],H=[3000n,400n],p=[];
 const X=[[0,2,2,2],[0,1,1,2],[0,0,0,2]], Y=[[0,0,0,0],[2,2,0,0],[2,2,2,2]];
 for(let j=0;j<3;j++)for(let i=0;i<4;i++)p.push([[[BigInt(i)*D+500n,BigInt(X[j][i])*200n],[BigInt(j)*D+500n,BigInt(Y[j][i])*200n]],O,P]);
 const c=[[D,220n],[D,140n]];p.push([c,U,V],[[sub(S,c[0]),sub(H,c[1])],U,V]);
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
console.log(JSON.stringify(exactFourByThree(),null,2));
