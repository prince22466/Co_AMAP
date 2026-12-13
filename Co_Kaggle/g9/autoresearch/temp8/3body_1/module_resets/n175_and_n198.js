/*
Exact scaled controls, Q(sqrt(2)), no production poses.

Modes 0--3: fixed T9,T8,T4,T3 axial banks (97 squares), and a six-by-thirteen
45-degree core. At 19/2+3s (s=sqrt(2)) one corner clips, leaving 174. All 175
fit at (15+19s)/3, then 4+7s by shifting one column, and finally
(14+19.5s)/3 = 13.8590548221 by the paid outer row/one end square shift.
The tightest still loses to S13 13.7640500515.

The intact corner banks give lower UV=(10-r,5-W-r) and upper bounds
(2W-9+r,W-4+r), r=1-s/2, in unnormalized U=x+y,V=x-y. With 78 tilted
units each of the 6x13 floor labels is occupied; each rank's offsets are
nondecreasing. At 13.85<=W<=(14+19.5s)/3, row j=0 spans SW tip V=-8,
forcing U_4,0>=10+4s. Cell (0,0) spans NW first tooth U=W-3, so
V_0,0>=5-W. Cell (0,11) then spans SW V=8, so U_4,11>=10+4s; (4,0)
spans NW U=W+3, so V_4,11>=5-W+11s. Nonoverlap with (4,11) forces the
highest corner's U or V to take the full next rank, while the other can
save at most r. Wall 2W>=15-W+19s-r is sharp for this inventory and
these fixed banks. Smaller W embeds by downward closure of each T bank.

Modes 4--5: 130 upright corner units and two separated 4x5 panels of
diamonds. The middle gives 195 total with either all 25 D or 23 D + 2 U.
The mixed alternative relocates parts of the two outer rows, genuinely
repaying two full notches. For arbitrary translated D plus any subset of
six registered U returns, fixed ends and side stairs give 25 available
markers (U-lines j+.22, j=-2..2 with V offsets 0 or .20). Four distinct
registered notches charge markers strictly, leaving two unmarked extra
returns, so the center caps at 27. Total <=197 at W14.535535 for these
materials, one short of the proposed 198->227->258 guarded .00615 chain.
Both are family closures, not general lower bounds or score advances.
*/
function exactScaleControls(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[];
 for(let mode=0;mode<6;mode++){
 const S=[[912,288],[480,608],[384,672],[448,624],[1056,240],[1056,240]][mode],p=[];
 function up(c,t){
  for(let i=0;i<t;i++)for(let j=0;j<t-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];
   if(c[0])x=sub(S,x);if(c[1])y=sub(S,y);p.push([x,y,0]);
  }
 }
 if(mode<4){
  for(let [c,t] of [[[0,0],9],[[1,1],8],[[0,1],4],[[1,0],3]])up(c,t);
  for(let i=0;i<6;i++)for(let j=0;j<13;j++){
   if(mode===0&&i===5&&j===12)continue;
   let u=[960,96*i+48],v=add(sub([480,0],S),[0,96*j+48]);
   if(mode===2&&i===5)v=add(v,[-288,192]);
   if(mode===3&&j===12){u=add(u,[-96,48]);if(i===0)v=[864,0];}
   p.push([hf(add(u,v)),hf(sub(u,v)),1]);
  }
 }else{
  for(let [c,t] of [[[0,0],4],[[1,1],4],[[0,1],10],[[1,0],10]])up(c,t);
  function uv(U,V,t){p.push([add(hf(S),mulD(sub(U,V))),add(hf(S),mulD(add(U,V))),t]);}
  const A=[-144,288];
  for(let z of [-1,1])for(let i=0;i<4;i++)for(let j=-2;j<=2;j++)uv(m(add(A,[48+i*96,0]),z),[96*j,0],1);
  for(let j=-2;j<=2;j++){
   if(mode===5&&Math.abs(j)===2){for(let z of [-1,1])for(let k=0;k<2;k++)uv([z*(48+96*k),z*48],[96*j,0],1);}
   else for(let i=-2;i<=2;i++)uv([96*i,0],[96*j,0],1);
  }
  if(mode===5){uv([0,0],[-240,0],0);uv([0,0],[240,0],0);}
 }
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
console.log(JSON.stringify(exactScaleControls(),null,2));
