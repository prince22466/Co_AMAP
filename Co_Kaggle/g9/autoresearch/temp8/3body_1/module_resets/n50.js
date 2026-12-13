/*
Exact n50 rational wall reset controls, generated without source poses.
At W=7.556, the unshifted 4x4 3-4-5 core and four upright corner banks fit 44.
Moving the upper two tilted rows +.115 along U and the lower two -.115 opens
one paid upright seat each in two opposing corners. The exact 46 is still
behind the plain 49-unit upright grid, so no n50 fitting was run.

Separate three-core Latin exchange: integer shifts preserve marker counts but
vacated markers need real upright footprint. For the tested origins
(0,t), (t,2t), (2t,0) and alternate (t,0), (2t,t), (0,2t), t=4 is stopped by
cross-strip clashes. At t=5 exchanging the middle strip leaves an interior
required marker in a lane of x+y width sqrt(2), less than the upright width 2.
At t=6,7 the outside columns must share a sign. An isolated interior switch
still has the narrow-lane stop; with two adjacent switches, markers force
incompatible upright shifts (both axes >=2.5-3d vs <=d-.5, d=1/sqrt(2)).
For three switches, extreme marker pairs impose the same clash by ordering
within rows/columns. This is specific to these shifts at h=5d-3, not all splits.
*/
function exactN50(){
 const W=75560,H=W/2,add=(a,b)=>a.map((v,i)=>v+b[i]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1],rot=([x,y])=>[-y,x],O=[5,0],P=[0,5],U=[4,3],V=[-3,4],m=(a,k)=>a.map(x=>x*k);
 return [0,1].map(mode=>{
 const p=[];
 for(let i=0;i<4;i++)for(let j=0;j<4;j++)p.push([add(m(U,(-15000+10000*i+(mode?(j>=2?1150:-1150):0))/5),m(V,(-15000+10000*j)/5)),U,V]);
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){
  const regular=4*(i+1)+3*(j+1)<=16.446, special=i===1&&j===2;
  if(!regular&&!(mode&&special))continue;
  let c=[-H+5000+10000*i,-H+5000+10000*j];
  for(let k=0;k<4;k++,c=rot(c))if(regular||k%2===0)p.push([c,O,P]);
 }
 const support=([,u,v],a)=>Math.abs(dot(u,a))+Math.abs(dot(v,a));
 let walls=0,pairs=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const A=p[i];
  for(let a of [O,P]){if(25*Math.abs(dot(A[0],a))+5000*5*support(A,a)>25*5*H)throw Error('wall '+mode+' '+i);walls+=2;}
  for(let j=0;j<i;j++){
   const B=p[j],dx=add(A[0],m(B[0],-1));
   const g=[A[1],A[2],B[1],B[2]].map(a=>5*Math.abs(dot(dx,a))-5000*(support(A,a)+support(B,a)));
   if(Math.max(...g)<0)throw Error('collision '+mode+' '+i+' '+j+' '+g);
   if(Math.max(...g)===0)tangent++;pairs++;
  }
 }return {mode,n:p.length,pairs,walls,tangent,W:W/1e4};
 });
}
console.log(JSON.stringify(exactN50(),null,2));