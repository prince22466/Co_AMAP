/*
Source-free n205 clipped 11x11 grain control. W=7+11d, d=1/sqrt(2),
retain four upright T6 and center 11x11 D grid less four tip diamonds.
Exact 84U+117D=201 (20,100 pair and 804 walls). Loses S13 n201.
A hypothetical true205 from same width has nontrivial guarded reward,
but no such geometry found.

Release every one of the 84 upright units. With only 117 clipped-core D
held, any additional unit must stay wholly in one of four disjoint side-7
right triangles. At |z|=|Y-W/2|<=1.5, free x-gap on each side equals
g+max(|z|,2d-|z|), g=(7-11d)/2, at most g+1.5<1.111. For center of a
candidate in the left gap, x>=.5 by wall, and its distance to retained D
center (g+2d,sgn(z)d) relative to mid-y is at most
sqrt(.526²+.793²)<1. Similarly all four sides. So remaining centers
have both distances to middle axes >1.5, and their units are entirely
outside middle strips with distance 1.5-d>d. The four removed tips
never touched these outer quadrants, so the retained grain forces
|X-W/2|+|Y-W/2|>=11d there. Inward coordinates in each corner triangle
then satisfy nonnegative x,y and x+y<=W-11d=7.

For generic y=j-epsilon, j=1..7, the available total per triangle is
21+7epsilon. Upright units pay 1; arbitrary tilted units pay at least
2/(1+sqrt(2)) even under favorable phase, by the two-line chord lower
bound or plateau when axial. Sum across four before integer rounding:
88 required returns consume four more than capacity if all upright, so
need at least ceil(4/(3-2sqrt(2)))=24 nonuprights anywhere among them.
If a specific triangle receives 22, it needs at least six nonuprights.
This rules out a small repair with the 117 held, not existence of 205
with larger changes, other geometry, or paid arbitrary-angle triangles.
*/
function exactN205Clipped(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[672,528],O=hf(S),out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1])for(let i=0;i<6;i++)for(let j=0;j<6-i;j++){
   let x=[96*i+48,0],y=[96*j+48,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }
 for(let i=-5;i<=5;i++)for(let j=-5;j<=5;j++)if(Math.abs(i)!==5||Math.abs(j)!==5){
 let t=1,x=i,y=j;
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
console.log(JSON.stringify(exactN205Clipped(),null,2));
