/*
Source-free asymmetric n85/n126 lift and n42 winding defect ledger.

n85 exactly at 5.5+6d (d=1/sqrt(2)), bank counts T5,T5 with the innermost
bottom conflict omitted, T4,T4 opposite, centered 6x6 diamond grain moved
up .5. A plain two-border lift fits 125. Actual asymmetric n126 at
W=7.5+6d is constructed without donor poses. Put same 6x6 at y+2 in the
left room, replace original bottom row with continuous x=0..9 at y=2..3,
then adjust T4 bank support above; this leaves its lower right corner
untouched. Two bottom rows and two right columns add 36, and true
five-piece R5 corner return pays the 126th. Width ties S13, no earned gain.

For hypothetical n127 with 89 U and a single solid 6x6 diamond grain, plus
two arbitrary additional units, W=11+delta with delta<=.759:
Every generic two-axis marker phase puts at least 32 markers in the
solid diamond, so it must count exactly32 given 89 U. Set R=6d=4+r,
let z,w be distances from center coordinates to nearest phase point mod 1.
Four orthants count T_floor(R-offset)+1 at offsets
z+w, 2-z-w, 1-|z-w|, 1+|z-w|. Min32 requires |z-w|>r. All independently
available phases force, after coordinate swap as needed, C=(P+mu+alpha,
Q+mu+.5+beta), mu=(1+delta)/2, |alpha|+|beta|<=tau=delta-(.5+r).
If tau<0 the 89U cannot all be paid. At each of nine interior vertical
rails h=i-P, |h|<=4, core contributes 8-2|h| markers yet its vertical
chord costs at least 2(R-|h|-(eta+tau)), eta=(1-delta)/2. Remaining
uprights fill their marker count, so spare chord <=1-2r+2tau<=.5474373.

Every extra is unmarked and has chord <1 on generic rail lines; its
center lies in a gap [p,p+delta]. For unoriented positive components c,s,
w=c+s, its two rail crossings must be tapered, each center distance
>=w/2-delta*cs. A wall gap would need w<=delta*(1+cs), impossible because
w/(1+cs)>=2sqrt(2)/3. For an interior gap the two endpoint chords each
need >=(w-delta)/(cs)-delta>=4d-3delta>=.5514271, since both chords
are positive and sum to (w-delta)/(cs), and each <=delta. Therefore the
two extras could only use the two remaining exterior rails, but together
need >delta at each. Upright extras have a unit chord and are excluded
directly. Not a general n127 result; shifted/incomplete solid, fewer
uprights, or larger width are outside the certificate.

n42 proposed winding at W6.98: exactly eight overlaps, each of four
outer diamonds hits both facing T3 teeth. Removing these four makes
exact38. The 32 fixed crown U leave a central (2+h)^2 area and four
h-wide arms, h=W-6<1. No extra center may sit in a narrow arm by center
chord >=1. Any protrusion costs a disjoint slit interval l, cap depth
l*cs<=l/2 and area<=l²/4, so the four arms add <=h² total. Available
area (2+h)²+h²<10, so arbitrary additional squares with this crown
cannot pay 42. This is a fixed-material proof and no new score.
*/
function exactN85Asymmetric(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[528,288],O=hf(S),d=[0,48],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1]){let n=ey?4:5;
 for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   if(ex===1&&ey===0&&i===4&&j===0)continue;
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }}
 for(let i=-2.5;i<=2.5;i++)for(let j=-2.5;j<=2.5;j++)p.push([add(O,m(d,i-j)),add(add(O,[48,0]),m(d,i+j)),1]);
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
console.log(JSON.stringify(exactN85Asymmetric(),null,2));

function exactN126Asymmetric(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[720,288],L=[528,288],R=sub(S,[864,0]),O=hf(L),d=[0,48],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],push=(x,y,t=0)=>p.push([x,y,t]);
 for(let j=0;j<3;j++)for(let i=0;i<9;i++)push([96*i+48,0],[96*j+48,0]);
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<4;i++)for(let j=0;j<4-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(L,x);y=ey?sub(S,y):add([288,0],y);push(x,y);
 }
 for(let i=-2.5;i<=2.5;i++)for(let j=-2.5;j<=2.5;j++)push(add(O,m(d,i-j)),add(add(O,[240,0]),m(d,i+j)),1);
 for(let i=0;i<2;i++)for(let j=0;j<9;j++)push(add(L,[96*i+48,0]),add(R,[96*j+48,0]));
 for(let i of [[48,0],sub(R,[48,0])])for(let j of [[48,0],sub(R,[48,0])])push(add([864,0],i),j);
 push(add([864,0],hf(R)),hf(R),1);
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
console.log(JSON.stringify(exactN126Asymmetric(),null,2));

function exactN42Winding(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[6980,0],out=[],clashes=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,1000],a=[1980,0],b=[3980,0],Q=[1000,0],R=sub(S,d),T=sub([3960,0],d);
 for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)for(let x of[-1,1])for(let y of[-1,1])p.push([m(sub(S,[1000+2000*i,0]),x),m(sub(S,[1000+2000*j,0]),y),0]);
 for(let x of[-1,1])for(let y of[-1,1]){p.push([m(a,x),m(b,y),0],[m(b,x),m(a,y),0],[m(Q,x),m(a,y),0]);}
 for(let z of[-1,1])p.push([m(R,z),[0,0],1],[[0,0],m(R,z),1],[m(T,z),[0,0],1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [add(S,x),add(S,y),sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))clashes.push([i,j]);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch,clashes});}
 return out;
}
console.log(JSON.stringify(exactN42Winding(),null,2));
