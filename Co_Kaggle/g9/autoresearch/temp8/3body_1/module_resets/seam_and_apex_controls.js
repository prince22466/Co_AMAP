/*
Source-free n108 two seam controls plus n86 paid wall retype.

At W=8+2sqrt(2), keep T7 NW/SE, T3 SW/NE, and four tilted rows per side.
Both exact 104 cases pass: aligned whole 4x9 and split 4x4/4x4 plus four
center units. Neither beats n104 S13. The larger release removes both
facing strips, gives 92 retained, expects sixteen. In t=d(x-y),
v=d(x+y-W), held end rectangles have |t|<=2 and v from ±2p to ±B
with p=sqrt(2)-.5 and B=2+2sqrt(2). Tq and walls require an extra
incircle center at inward x+y>=q+1: in a stair slot the two adjacent
toes and edge wall impose it. Thus free centers |t|<=2, |v|<=B, and the
two held rectangles force |v|<=2p. Take five cuts v=0,±p,±2p.
Central usable length 4; each ±p usable 5 via the actual T7 profile;
at held faces ±2p only outside t∈[-2,2] counts, length <=.828427 each.
Any such square pays at least one: nearest offset e<=p/2; if a plateau
then ≥1/c. If both positive taper sum=(w-p)/(cs), and if second absent
nearest taper≥same. Here w-p-cs=1-p-(w-1)^2/2>=0. Axial choose a
strictly interior line (e<=p/2<.5) rather than relying on its edge.
Capacity 15.656854 <16. This covers center and portal movement with
exact 92 retained. No actual 107 or unrestricted n108 cap.

n86 diagnostic: rotate the known asymmetric n85 T5/T5 west and T4/T4
east with one west tooth omitted. Delete both x-apex diamonds of the
6x6 core and place two U in the actual side notches; exact85 at the
same W0=5.5+3sqrt(2), new material counts 34D+51U. All other material
is accounted, but no 86. For W0<=W<=9.801, y apices held, selecting
any subset of released x tips and moving U freely leaves at most the
required 49/50/51 unit-marker slots on full rails. A single additional
arbitrary-angle square needs a transverse chord >.613 at one generic
phase, whereas every residual interval is <=.5721. Releasing one U
and asking for two arbitrary replacements also fails: both must pay
the unique lost U slot at each extreme generic phase. If they have
same center sign use the phase shifted against them, and available
three-row capacity <=1.5894<2*.8284. If they have opposite signs the
vacancy must be row zero at both extremes, forcing each near center;
then one extreme center payments >1.582 >1+.4726. This is only this
fixed D inventory with y tips held, and does not exclude other n86
materials. No score gain or numerical optimizer.
*/
function exactN108Seam(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[768,192],O=hf(S),out=[];
 for(let mode=0;mode<2;mode++){
 const p=[];
 for(let [ex,ey,n] of [[0,0,3],[1,1,3],[0,1,7],[1,0,7]])for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*96+48,0],y=[j*96+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 let V=mode?[[0,0],...[-1,1].flatMap(z=>[0,1,2,3].map(i=>[z*(96*i-144),z*192]))]:Array.from({length:9},(_,i)=>[96*(i-4),0]);
 for(let i=0;i<4;i++){let t=[96*i-144,0];for(let v of V)p.push([add(O,mulD(add(t,v))),add(O,mulD(sub(v,t))),1]);}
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
console.log(JSON.stringify(exactN108Seam(),null,2));

function exactN86Retype(){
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
 for(let i=-2.5;i<=2.5;i++)for(let j=-2.5;j<=2.5;j++)if(i+j!==5&&i+j!==-5)p.push([add(O,m(d,i-j)),add(add(O,[48,0]),m(d,i+j)),1]);
 for(let c of p){let x=c[0];c[0]=c[1];c[1]=sub(S,x);}
 p.push([[144,0],O,0],[sub(S,[48,0]),O,0]);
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
console.log(JSON.stringify(exactN86Retype(),null,2));
