/*
Four independently exact, source-free construction controls.

88 at 9.979 and 108 at 10.980: independently phased full-length,
straight K-unit bars, with upright-only wings. The explicit two constructions
have respectively slopes 1/4,81/400. For the cap, if c_i>= (K-1)/K, width W
forces |t_i|>a=.22/.20. All bar chords cross [W-KC,KC], C=min c_i, each
with length 1/c_i. Fixed vertical order on that interval leaves exterior
gap sum >=a(2KC-W) at the midpoint. With m>=K-2, necessary width
(K-3)sqrt(1+a²)+1/C+a(2KC-W)>W for all C≥(K-1)/K. Thus m<=K-3.
K-1 generic full lines each cap remaining upright pieces at K-1-m by their
unit chords. Total at most (K-1)²+m, giving 88/108 at these widths.
Unheld/arbitrary piece types are not excluded. The gap-cliff targets
91/111 would need at least three new seats outside this material class.

174 at W13.710: 2T12 opposing sides and 18 diagonal squares. Generated
as the two-opposed-bank tube with 144U, then twelve upright additions and
a single central track. Still wider than S13 174 by .0028932. The proposed
additional seat cannot be repaid just by releasing the outermost upright
and first diagonal within one 2.710-square terminal box, with the second
diamond held. Incircle fits force x<=1.21; three centers sorted by y
must jump >.704 each; the two upper ones constrained by the held diamond
then force the low angle nearly upright (c-s>.878), and the bottom/next
projections cannot separate. No bound on a release beyond this terminal.

38 at W6+1/sqrt(2): new far-apart two-marker transverse relay, exact
but ties S13. Separate unequal rational bars were proposed and rejected:
first one hits upright label (1,1) of clipped SW corner. No scored n38.

Strengthened signed n51 section injection: independent column y phases
r=(.838,.838,.690,.900,.700,.986,.838); x_i=i+.838. Assign one unique marker
to each original tilted placement as recorded below. Full markers 49, min
positive transverse slack .02667965644, so independent center shifts ≤.01
per world coordinate retain all assigned markers. ANY subset of these
18 diamonds at those local shifts and freely placed upright units caps at
49. This does not exclude other angles or relocated tilted geometry.
*/
function exactN91Spine(){
 const D=68000,W=[678572,0], p=[],add=([a,b],[c,d])=>[a+c,b+d],sub=([a,b],[c,d])=>[a-c,b-d],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>17*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?m(x,-1):x,O=[[1,0],[0,1]],T=[[4,1],[-1,4]],dst=([x,y],a)=>add(m(x,a[0]),m(y,a[1])),dot=([x,y],[a,b])=>x*a+y*b;
 const supp=(t,a)=>t?[0,D*T.reduce((s,n)=>s+Math.abs(dot(n,a)),0)/34]:[D*(Math.abs(a[0])+Math.abs(a[1]))/2,0];
 for(let j=0;j<7;j++)for(let i=0;i<10;i++)p.push([[680,10000+16000*i],[17850,11000+4000*i+17000*j],1]);
 for(let [j,n] of [[0,7],[1,3]])for(let i=0;i<n;i++)p.push([sub(W,[34000+68000*i,0]),[34000+68000*j,0],0]);
 for(let [j,n] of [[0,6],[1,2]])for(let i=0;i<n;i++)p.push([[34000+68000*i,0],sub(W,[34000+68000*j,0]),0]);
 let pairs=0,walls=0,tangent=0;for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i];
  for(let [z,a] of [[x,O[0]],[sub(W,x),O[0]],[y,O[1]],[sub(W,y),O[1]]]){if(sg(sub(z,supp(t,a)))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],q=[sub(x,u),sub(y,v)];
   let z=[...(t?T:O),...(f?T:O)].map(a=>sg(sub(abs(dst(q,a)),add(supp(t,a),supp(f,a)))));
   if(z.every(x=>x<0))throw Error('pair '+i+','+j);if(z.every(x=>x<=0))tangent++;pairs++;
  }
 }return {n:p.length,W:W[0]/D,pairs,walls,tangent};
}
console.log(JSON.stringify(exactN91Spine(),null,2));

function exactN111Spine(){
 const Z=166561n,D=800000n*Z,W=[D*549n/50n,0n], p=[],add=([a,b],[c,d])=>[a+c,b+d],sub=([a,b],[c,d])=>[a-c,b-d],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){let sign=x=>x===0n?0:x>0n?1:-1;if(!a)return sign(b);if(!b||a*b>0n)return sign(a);return (a*a>Z*b*b)?sign(a):sign(b);}
 const abs=x=>sg(x)<0?m(x,-1n):x,O=[[1n,0n],[0n,1n]],T=[[400n,81n],[-81n,400n]],dst=([x,y],a)=>add(m(x,a[0]),m(y,a[1])),dot=([x,y],[a,b])=>x*a+y*b;
 const ai=x=>x<0n?-x:x; const supp=(t,a)=>t?[0n,D*T.reduce((s,n)=>s+ai(dot(n,a)),0n)/(2n*Z)]:[D*(ai(a[0])+ai(a[1]))/2n,0n];
 for(let j=0n;j<8n;j++)for(let i=0n;i<11n;i++){let x=D*(481n+800n*i)/(2n*Z);p.push([[0n,x],[D*199n/500n,x*81n/400n+D*(2n*j+1n)/800n],1]);}
 for(let [j,n] of [[0n,8n],[1n,3n]])for(let i=0n;i<n;i++)p.push([sub(W,[D/2n+D*i,0n]),[D/2n+D*j,0n],0]);
 for(let [j,n] of [[0n,7n],[1n,2n]])for(let i=0n;i<n;i++)p.push([[D/2n+D*i,0n],sub(W,[D/2n+D*j,0n]),0]);
 let pairs=0,walls=0,tangent=0;for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i];
  for(let [z,a] of [[x,O[0]],[sub(W,x),O[0]],[y,O[1]],[sub(W,y),O[1]]]){if(sg(sub(z,supp(t,a)))<0)throw Error('wall '+i);walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],q=[sub(x,u),sub(y,v)];
   let z=[...(t?T:O),...(f?T:O)].map(a=>sg(sub(abs(dst(q,a)),add(supp(t,a),supp(f,a)))));
   if(z.every(x=>x<0))throw Error('pair '+i+','+j);if(z.every(x=>x<=0))tangent++;pairs++;
  }
 }return {n:p.length,W:Number(W[0])/Number(D),pairs,walls,tangent};
}
console.log(JSON.stringify(exactN111Spine(),null,2));

function exactN175Tube(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[13710,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let i=0;i<12;i++)for(let j=0;j<12-i;j++){
   let x=[i*1000+500,0],y=[j*1000+500,0];
   p.push([x,sub(S,y),0],[sub(S,x),y,0]);
 }
 for(let j=0;j<18;j++){const c=[6855,500*j-4250];p.push([c,c,1]);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,500]:[500,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[500,500]:[1000,0],v2=t!==f?[1000,500]:[0,1000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN175Tube(),null,2));

function exactN38Relay(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[],d=[0,48],z=[0,0];
 for(let mode=0;mode<1;mode++){
 const S=[576,48],p=[], X=[1,1,2,4,5,5],Y=[1,1,3,3,5,5];
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)p.push([add([96*i+48,0],i>=X[j]?d:z),add([96*j+48,0],j>=Y[i]?d:z),0]);
 for(let [x,y] of [[0,0],[4,4]])p.push([[(x+1)*96,24],[(y+1)*96,24],1]);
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
console.log(JSON.stringify(exactN38Relay(),null,2));

console.log(JSON.stringify({n51AssignedMarkers:[{"i":1,"j":2,"k":"P","l":0,"slack":0.5857864376269047},{"i":2,"j":1,"k":"M-","l":0,"slack":0.14800000000000024},{"i":2,"j":2,"k":"M+","l":0,"slack":0.02667965644035697},{"i":2,"j":3,"k":"P","l":1,"slack":0.4377864376269046},{"i":3,"j":0,"k":"N","l":0,"slack":0.5237864376269049},{"i":3,"j":1,"k":"M-","l":1,"slack":0.1833203435596421},{"i":3,"j":2,"k":"M+","l":1,"slack":0.06199999999999983},{"i":3,"j":3,"k":"M+","l":2,"slack":0.3522135623730953},{"i":3,"j":4,"k":"P","l":2,"slack":0.6451067811865482},{"i":4,"j":1,"k":"N","l":1,"slack":0.5691067811865477},{"i":4,"j":2,"k":"M-","l":2,"slack":0.27621356237309513},{"i":4,"j":3,"k":"M-","l":3,"slack":0.138},{"i":4,"j":4,"k":"M+","l":3,"slack":0.2593203435596426},{"i":4,"j":5,"k":"P","l":3,"slack":0.44778643762690484},{"i":5,"j":2,"k":"N","l":2,"slack":0.43778643762690506},{"i":5,"j":3,"k":"M-","l":4,"slack":0.02667965644035697},{"i":5,"j":4,"k":"M+","l":4,"slack":0.1479999999999997},{"i":6,"j":3,"k":"N","l":3,"slack":0.5857864376269047}]},null,2));
