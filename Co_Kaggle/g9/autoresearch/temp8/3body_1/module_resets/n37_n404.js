/*
n37 and n404 construction controls; no outside coordinates or fitting.

n37: exact 37 at 6.82842712474619 with symmetric 2-gap corner returns,
and 6.68198051533946 with cyclic nonlocal export, holding the upright perimeter
inventory and centered 3x3 diamond. Both lose to S13 6.598619609244365.
For h=W-6<=.60, every extra center stays at least d-.30 from inner walls
(d=1/sqrt(2)); otherwise its chord consumes more than a wall's entire
slack. The centered nucleus and walls allow only two incircles per corner.
Eight extras therefore require exactly two in every corner. If gA,gB are
the pair's west/south chord charges, some rotated pair has gA+gB<=h.
For K=4+h-3d, actual SAT for the pair requires K>=4d-(gA+gB)/2.
One way to derive it is to normalize the absolute separating normal by
C+S, use lambda=(C-S)/(C+S) after reflecting/swapping roles, and minimize
each support expression over its orientation. Lower envelopes in each
angle half are positive trigonometric linear combinations, so suffice
angle 0, normal beta, and pi/4. The two lower bounds are sqrt(2)-lambda/2
and sqrt(2)+lambda/2, plus chord relief of at most the half sum.
This contradicts h<=.60, only for this perimeter and fixed centered solid.
The cyclic width is a paid constructive improvement, not a sharp bound.

n404: with k=20, slack h=.565, choose 3x3 generic marker phases at
increments 1/5, entirely inside (h,1)^2. Each upright takes 9 markers.
A solid rectangle of m*n unit squares at either 3-4-5 sign gives at least
9*m*n-5, even independently translated. In coordinates scaled by five,
retain world lattice residues x,y in {0,1,2} mod5. Set a=4x+3y,b=-3x+4y.
Count a=7b mod25 in bins [A,A+25m),[B,B+25n) with retained residues.
Any 5-unit run takes exactly five per single generic phase (five parallel
lines advance by .2 and the longitudinal pitch is 5), so trim m,n mod5.
Allowed translation lattice has generators (125,0),(35,5), leaving
A=0..124,B=0..4; the exact replay enumerates 10,000 registers and maximum
deficit five. Sign reflection permutes retained residues.
With R such rectangles and B other loose nonuprights, any n404 packing
needs 5R+9B>=36; in particular 7 or fewer rectangles alone cannot reach
it. Eight+ fragments or alternative bearings remain open. Opposite
sign physical control extends a legal four-unit seed by disjoint
one-unit frames to 400 at W20.565, only tying grid. The .00519 propagated
gain for 404+ is counterfactual, not a result.
*/
function exactN37(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],z=[0,0],one=[96,0];
 for(let mode=0;mode<2;mode++){
 const h=mode?[ -240,216]:[-192,192],S=add([576,0],h),L=add([384,0],h),p=[];
 for(let i=0;i<2;i++)for(let j=0;j<2;j++)p.push([i?sub(S,[48,0]):[48,0],j?sub(S,[48,0]):[48,0],0]);
 function cycle(x,y,t){for(let k=0;k<4;k++){p.push([add(x,one),add(y,one),t]);[x,y]=[sub(L,y),x];}}
 let off=mode?[z,add(one,h),add([192,0],h),add([288,0],h)]:[z,add(one,hf(h)),add([192,0],hf(h)),add([288,0],h)];
 for(let t of off)cycle(add(t,[48,0]),[-48,0],0);
 if(mode){cycle(d,sub(L,m(d,5)),1);cycle(m(d,2),sub(L,m(d,6)),1);}
 else{cycle([48,0],add([48,0],d),1);cycle(add([48,0],d),[48,0],1);}
 for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)p.push([add(one,add(hf(L),m(d,i-j))),add(one,add(hf(L),m(d,i+j))),1]);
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
console.log(JSON.stringify(exactN37(),null,2));

function threeFourFivePhaseCap(){
 const mod=(a,b)=>((a%b)+b)%b, C=[],witness=[];
 for(let m=1;m<=4;m++){const row=[],wr=[];for(let n=1;n<=4;n++){
  let worst=-Infinity,best=null;
  for(let A=0;A<125;A++)for(let B=0;B<5;B++){
   let cnt=0;
   for(let b=B;b<B+25*n;b++)for(let a=A+mod(7*b-A,25);a<A+25*m;a+=25){
    let x=(4*a-3*b)/25,y=(3*a+4*b)/25;
    if(!Number.isInteger(x)||!Number.isInteger(y))throw Error("inverse");
    if(mod(x,5)<3&&mod(y,5)<3)cnt++;
   }
   if(9*m*n-cnt>worst){worst=9*m*n-cnt;best=[A,B,cnt];}
  }
  row.push(worst);wr.push(best);
 }C.push(row);witness.push(wr);}
 return {deficits:C,witness,registers:4*4*125*5};
}
console.log(JSON.stringify(threeFourFivePhaseCap(),null,2));

function mixedSignControl(){
 const axes=[[[5,0],[0,5]],[[4,3],[-3,4]],[[4,-3],[3,4]]], dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
 const S=41130,scale=2000;
 const p=[[1400,1400,1],[3730,3730,2],[1000,4130,0],[4130,1000,0]];
 for(let h=2;h<20;h++){
  for(let i=0;i<h;i++)p.push([scale*i+1000,scale*h+2130,0]);
  for(let j=0;j<=h;j++)p.push([scale*h+2130,scale*j+1000,0]);
 }
 let walls=0,pairs=0,tangencies=0;
 const sup=(t,n)=>axes[t].reduce((r,u)=>r+Math.abs(dot(u,n)),0);
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i];
  for(let [d,n] of [[x,[5,0]],[S-x,[5,0]],[y,[0,5]],[S-y,[0,5]]]){
   if(25*d<1000*sup(t,n))throw Error('wall '+i);walls++;
  }
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j];let g=Math.max(...[...axes[t],...axes[f]].map(n=>5*Math.abs(dot([x-u,y-v],n))-1000*(sup(t,n)+sup(f,n))));
   if(g<0)throw Error('pair '+i+','+j);if(g===0)tangencies++;pairs++;
  }
 }
 return {n:p.length,w:S/scale,pairs,walls,tangencies};
}
console.log(JSON.stringify(mixedSignControl(),null,2));
