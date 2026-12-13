/*
Source-free n264 bracket and n89 split-plate/crest controls.

At W=16.719, straight 2T15 with 22 axial diamonds gives exact262; the
tooth-registered endpoint comparator gives exact261. Its held paired
upright fronts and central diamonds are spaced L=2sqrt(2) apart in UV.
In the interrupted T14 channel, with those triples held, fourth free
body cannot squeeze between them. Fold candidate to x∈[0,sqrt(2)], y>=0.
Middle |y|<=.5 needs x>=1 (next cap needs x<=L-1).
Outside, its contact face with two touching upright neighbors gives
y <= x+lambda-m, lambda=.719/sqrt(2), m=max(c,s). Incircle checks place
the center within the finite face's extent, and own separator from held
diamond implies x>=.95290189. Then r=sqrt(2)-x<=.462. Any two upper
centers have squared distance <=(.462+r)^2+(.716-r)^2<1 (convex max at
bounds); likewise lower. In the middle strip at most two centers fit,
and if exactly two, one has y>=.280 after reflection. To fit four,
the top-to-positive-middle differences alpha<=.415+r and
beta<=.936-r-(m-d), d=1/sqrt(2). If r>=.06 they violate incircle separation;
else that separation forces beta>.879, alpha>.35 and m<.765.
Top-square own-axis projections between the two centers then have
maximum <.969 along one axis and <.5 on the other, insufficient even to
clear the middle incircle. Three free roles sharp in this one registered
packet. The straight262 control has different phase; not a global cap.

n89 full89 control at W0=5+7d: 25 central diamonds, four T4 corner
banks, four six-square rims. This ties S13. Interior proposed target
keeps only T3 and four crest seats per corner, with centers independently
allowed in their original unit cells and arbitrary angles. Corner extras
stay wholly within q=x+y<=H=W-5d. Within each crest cell the two inside
lower strips are forbidden by T3 or the wall. A rotated crest has
a,b>=.5 in local center coordinates, contains its old tip (1,1),
and (1-d/2,1-d/2) lies in its incircle; therefore the segment between
those points stays occupied. For W<W0, any other center necessarily
q>=4.700: floor sum=3 falls within one crest incircle; for floor sum=4,
fractions r>=s, if r>=.5 the adjacent crest is within radius 1;
otherwise r²+s²>=.25 from the T3 tip, and difference r-s >=sqrt(.5-(r+s)^2)
forces distance to that crest <1 whenever r+s<.7.
In X=d(x-y),Y=d(q-5), a further square at -.3d<=Y<1-z, z its support,
has a q=5 chord containing [X-.375,X+.375]. Each such chord fits between
the four fixed crest points v=x-y in {-3,-1,1,3} or side walls v=±5.
Each of the five slots takes at most one unit: horizontal center span
<=sqrt(2)-.75 and vertical span <=.5+.3d give diagonal <1. Cap five
further squares per corner, total <=85 in that declared material chart
for W<W0. Does not cover cross-chamber reallocations or crest departures.
*/
function exactN264Flat(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[16719,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let i=0;i<15;i++)for(let j=0;j<15-i;j++){
   let x=[i*1000+500,0],y=[j*1000+500,0];
   p.push([x,sub(S,y),0],[sub(S,x),y,0]);
 }
 for(let j=0;j<22;j++){const c=[8359.5,500*j-5250];p.push([c,c,1]);}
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
console.log(JSON.stringify(exactN264Flat(),null,2));

function exactN264Registered(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[16719,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let i=0;i<15;i++)for(let j=0;j<15-i;j++){
   let x=[i*1000+500,0],y=[j*1000+500,0];
   p.push([x,sub(S,y),0],[sub(S,x),y,0]);
 }
 const c=[[2359.5,-1000],[2359.5,-500],[2359.5,0],[3359.5,0],...Array.from({length:17},(_,j)=>[4359.5,500*j])];for(let q of c)p.push([q,q,1]);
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
console.log(JSON.stringify(exactN264Registered(),null,2));

function exactN89SplitPlates(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[480,336],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[],d=[0,48],O=hf(S);
 for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++)p.push([add(O,m(d,i-j)),add(O,m(d,i+j)),1]);
 function cycle(x,y,t){for(let k=0;k<4;k++){p.push([x,y,t]);[x,y]=[sub(S,y),x];}}
 for(let i=0;i<4;i++)for(let j=0;j<4-i;j++)cycle([96*i+48,0],[96*j+48,0],0);
 for(let j=-3;j<=2;j++){let v=m(d,2*j),q=[480,48];cycle(hf(add(q,v)),hf(sub(q,v)),1);}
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
console.log(JSON.stringify(exactN89SplitPlates(),null,2));
