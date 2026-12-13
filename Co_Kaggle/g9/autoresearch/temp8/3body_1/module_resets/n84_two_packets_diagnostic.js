/*
Source-free n84 diagnostic at W9.679. Two diagonal 3x3 packets and
placed 64 uprights after omitting the (4,3) label. The undeleted
mixed orientation has nominal83, but overlapping (4,3),(5,4) upright
centers with |dx|=|dy|=.321 disqualify it. Actual exact82 here,
3,321 pairs and328 walls, worse than known exact83 control at lower W.
A separate hypothetical two-diamond swap has disjoint marker demands
in two halves of one phase, but would require its sole upright vacancy
to change row and column (with a decreasing missing-row transition).
This is a diagnostic about that host and exact phases, not an upper
bound on n84, or a score.
*/
function exactN84MixedAbort(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[19358,0],out=[],h=[1358,0],o=[0,0],d=[0,1000];
 for(let mode=0;mode<1;mode++){
 const p=[],A=[[2,1.5],[6.5,6]];
 for(let i=0;i<9;i++)for(let j=0;j<9;j++)if(!(i===4&&j===3)&&!A.some(([x,y])=>Math.abs(i-x)+Math.abs(j-y)<=1.5))p.push([add([2000*i+1000,0],i>=(j<=3?3:7)?h:o),add([2000*j+1000,0],j>=(i<=4?2:6)?h:o),0]);
 for(let [x,y] of A)for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)p.push([add([2000*x+1679,0],m(d,i-j)),add([2000*y+1679,0],m(d,i+j)),1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN84MixedAbort(),null,2));
