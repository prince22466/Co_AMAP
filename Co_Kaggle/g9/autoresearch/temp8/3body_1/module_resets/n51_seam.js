/*
Source-free n51 two-corner seam diagnostic and n40 centered apex stop.

At W=7.676, three upright T3 corners with T5 NW and 18 diamonds nominally
make 51, but both extreme T5 end teeth overlap other bank squares.
Deleting NW LL=(0,W-5) and (4,W-1) makes true 49 (31 upright +18 diamonds).
This exact native-axis test checks them all. For the specific fixed 18 D,
world sections x=i+.838 have free upright cardinalities at most
7,6,4,2,2,4,6, total 31. Any return would have to move tilted geometry or
retype the material. This is diagnostic only; W7.676 exact gear would
give .00201013 for true51, not for 49.

Separate n40 local centered south apex with fixed upright T3 teeth and
the two adjacent 45-degree flank supports: with d=1/sqrt(2), b=2d-1, new
illustrative bearing c>=s and x=0 requires Y>=1+(.5-s*b)/c from inner
upright corner faces, while clearing both flank squares needs Y<=2-c.
These meet at c=s=d only in this branch; translating or reassigning the
teeth/flanks is not constrained by this diagnostic. Conditional W6.800
price n40+n53 .00763672, no new layout or earned score.
*/
function exactN51Diagnostic(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[7676,0],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let [ex,ey,t] of [[0,0,3],[1,1,3],[1,0,3],[0,1,5]]){
  for(let i=0;i<t;i++)for(let j=0;j<t-i;j++){
   if(t===5&&((i===4&&j===0)||(j===4&&i===0)))continue;
   let x=[i*1000+500,0],y=[j*1000+500,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
  }
 }
 function place(x,y){p.push([hf(add(sub(x,y),add(S,[1000,0]))),hf(add(add(x,y),sub(S,[1000,0]))),1]);}
 for(let z of [-1,1]){for(let i=-2;i<=2;i++)place([0,1000*i],[0,z*500]);for(let i of [-3,-1,1,3])place([1000*i,0],[0,z*1500]);}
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
console.log(JSON.stringify(exactN51Diagnostic(),null,2));
