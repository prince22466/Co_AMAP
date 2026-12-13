/*
Source-free n228 three-packet material comparison.
At W=15.621320343559643, 201 upright quincunx-cleaned host roles and
three center-offset 3x3 diamond plates fit exactly. Alternate: replace the
two y apices of each plate by centers at its nominal center ±(0,7/4),
with the two opposite angles of cos=399/401,sin=40/401. Both global
chirality choices pass all 25,878 native SAT pairs and 912 walls, as does
the matched 27-diamond variant. Genuine material retyping, but each still
loses to S13 W15.596043116631693.

If a complete 3x3 plate is retained as a solid with any yaw, moved in
either direction by <(1-h)/2, and the four local upright shoulders
(P±1,Q+1),(P±1,Q−2) keep offsets in [0,h], then h>=3/sqrt(2)-1.5.
For a given hand choose the opposite two matching-sign shoulders. The
world-axis displacement bounds (<1.5,<2), and the projection on the
other plate normal <2, rule those out as separators. For each chosen
pair, projected separation along its remaining normal needs at least
1.5+.5(c+s); averaging opposite inequalities cancels the plate shift and
requires c(.5+h/2)+s(1+h/2)>=1.5. Under folded c>=s≥0 the maximum is
at c=s=1/sqrt(2). This only rules out this rigid full-plate and
four-shoulder chart; retyping apices changes the chart and is paid at
the original width, but no narrower W15.565 geometry was verified.
*/
function exactN228Rank(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[1296,144],h=[-144,144],d=[0,48],z=[0,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],A=[2,7,12],X=[],Y=[];
 for(let a of A){for(let j=a-2;j<=a+1;j++)X[j]=a+1;X[a+2]=a+3;
 for(let i=a-2;i<=a+2;i++)Y[i]=a;
 for(let r=-1;r<=1;r++)for(let s=-1;s<=1;s++)p.push([add(add([96*a+48,0],hf(h)),m(d,r-s)),add(add([96*a,0],hf(h)),m(d,r+s)),1]);
 }
 for(let i=0;i<15;i++)for(let j=0;j<15;j++)if(!A.some(a=>Math.abs(i-a)+Math.abs(j-a+.5)<=1.5))p.push([add([96*i+48,0],i>=X[j]?h:z),add([96*j+48,0],j>=Y[i]?h:z),0]);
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
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN228Rank(),null,2));

function exactN228Retyped(){
 const D=96n*401n,A=802n,z=[0n,0n],add=([a,b],[c,d])=>[a+c,b+d],m=([a,b],k)=>[a*k,b*k],sub=(a,b)=>add(a,m(b,-1n)),mul=([a,b],[c,d])=>[a*c+2n*b*d,a*d+b*c],half=([a,b])=>[a/2n,b/2n];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>2n*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?m(x,-1n):x, dot=([a,b],[c,d])=>add(mul(a,c),mul(b,d)),aU=[[[A,0n],z],[z,[A,0n]]],aD=[[[0n,401n],[0n,401n]],[[0n,-401n],[0n,401n]]];
 const d=[0n,D/2n],S=[27n*D/2n,3n*D/2n],h=[-3n*D/2n,3n*D/2n],Sup=(a,n)=>add(abs(dot(a[0],n)),abs(dot(a[1],n)));
 const res=[];
 for(let sign of [1n,-1n]){
 const p=[],X=[],Y=[],I=[2,7,12];
 for(let k of I){for(let j=k-2;j<=k+1;j++)X[j]=k+1;X[k+2]=k+3;for(let i=k-2;i<=k+2;i++)Y[i]=k;
  const x=add([D*BigInt(k)+D/2n,0n],half(h)),y=add([D*BigInt(k),0n],half(h));
  for(let i=-1n;i<=1n;i++)for(let j=-1n;j<=1n;j++){
   if(i===j&&i!==0n){const a=[798n,0n],b=[80n*sign*i,0n];p.push([[x,add(y,[i*D*7n/4n,0n])],[[a,b],[m(b,-1n),a]]]);}
   else p.push([[add(x,m(d,i-j)),add(y,m(d,i+j))],aD]);
  }
 }
 for(let i=0;i<15;i++)for(let j=0;j<15;j++)if(!I.some(k=>Math.abs(i-k)+Math.abs(j-k+.5)<=1.5))p.push([[add([D*BigInt(i)+D/2n,0n],i>=X[j]?h:z),add([D*BigInt(j)+D/2n,0n],j>=Y[i]?h:z)],aU]);
 let pairs=0,walls=0,tangencies=0;
 for(let i=0;i<p.length;i++){
  const [[x,y],a]=p[i];for(let [v,n] of [[x,aU[0]],[sub(S,x),aU[0]],[y,aU[1]],[sub(S,y),aU[1]]]){if(sg(sub(m(v,2n*A*A),m(Sup(a,n),D)))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const [[u,v],b]=p[j],dd=[sub(x,u),sub(y,v)];
   // Exact axial envelope broadphase: each unit half-span <=1/sqrt(2).
   if(sg(sub(abs(dd[0]),m(d,2n)))>0||sg(sub(abs(dd[1]),m(d,2n)))>0){pairs++;continue;}
   const G=[...a,...b].map(n=>sg(sub(m(abs(dot(dd,n)),2n*A),m(add(Sup(a,n),Sup(b,n)),D))));
   if(G.every(q=>q<0))throw Error('pair '+i+' '+j+' '+sign);if(G.every(q=>q<=0))tangencies++;pairs++;
  }
 }res.push({sign:Number(sign),n:p.length,pairs,walls,tangencies});
 }
 return res;
}
console.log(JSON.stringify(exactN228Retyped(),null,2));
