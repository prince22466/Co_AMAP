/*
Source-free n69 side mount control, exact n65 at W=8.800.
Four 3x3 upright corner grids and central 3x3 diagonal grain give 45.
Each of four side mouths takes 4 upright units plus one diamond:
tangential center offsets ±.9 at inward y=.5 and 2.16; D at y=1.33.
This is horizontally and vertically symmetric, and all 2,080 native SAT
pairs and260 walls are checked exactly in Q(sqrt(2)). The four missing
pieces need actual support/corner changes; the verified control is
wider than S13 for 65. At this width, 69 would price .00548803 across
69 and86 after guarded ordinary bordering, but no such layout exists
in this replay. No fit or score.
*/
function exactN69Mount(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[17600,0],O=hf(S),out=[],d=[0,1000];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<3;i++)for(let j=0;j<3;j++){
   let x=[i*2000+1000,0],y=[j*2000+1000,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)p.push([add(O,m(d,i-j)),add(O,m(d,i+j)),1]);
 function cycle(x,y,t){for(let z=0;z<4;z++){p.push([x,y,t]);[x,y]=[sub(S,y),x];}}
 for(let x of [[7000,0],[10600,0]])for(let y of [[1000,0],[4320,0]])cycle(x,y,0);
 cycle(O,[2660,0],1);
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
console.log(JSON.stringify(exactN69Mount(),null,2));
