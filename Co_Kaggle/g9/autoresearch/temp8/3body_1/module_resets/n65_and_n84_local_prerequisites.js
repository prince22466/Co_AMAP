/*
Source-free exact n65 tied control: four T4 upright corner banks and
central 5×5 45-degree core at W=5+5/sqrt(2). All 2,080 pairs and 260
walls pass. This does not improve the pinned S13 width.

Local narrower-tip prerequisite: W=8.53, M=W/2, d=1/sqrt(2).
If the old terminal center remains y0=M−4d=1.436572875 and the adjacent
wall ranks keep a .53 slot at y=1, no independent yaw can fit.
For z=y0−1, t=2z, fold c>=s, w=c+s. The cut is either plateau1/c
or, when tapered, (w−t)/(w²−1). This expression decreases on 1..sqrt(2)
and is >=sqrt(2)−t=.541067811865>.53. A retained-case center has to
move up to at least 1+d−.53/2=1.44210678; all four terminal directions
need independent payment. This is not a bound for unrestricted other
counts or a fully different material placement. No scored n65 here.

Separate n84 at W9.679: fixed 8×5 all-45-degree plaque uses at least 38
markers in 11×7 integer diagonal coordinates, and the sole opposite
parity 38 choice cannot coexist with a fixed center over all phase
shifts; at least39 for tested held placement. Unheld second attempt
two complementary 3² packets and 65U pays a physical collision between
the two actual inward host labels (4,3),(5,4) at dx=dy=.321. Removing
it gives only 82 via that chart, short even of verified matched83.
Different angles/placements remain open. No result or fitting.
*/
function exactN65Tie(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[480,240],O=hf(S),out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<4;i++)for(let j=0;j<4-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++){
 let t=1,x=i,y=j;if(mode&&Math.abs(i)===3.5&&Math.abs(j)===3.5){x=Math.sign(i)*3.75;y=Math.sign(j)*3.75;t=0;}
 p.push([add(O,mulD([96*(x-y),0])),add(O,mulD([96*(x+y),0])),t]);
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
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN65Tie(),null,2));
