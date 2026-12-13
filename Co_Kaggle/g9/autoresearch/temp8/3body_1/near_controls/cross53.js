function cross53(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[3972,0],B=[2472,0],p=[];
 for(let [x,y] of [[0,0],[736,0],[1472,0],[1972,0],[0,972],[0,1472]]){
  const u=[x+250,0],v=[y+250,0];p.push([u,v,0],[sub(B,u),sub(B,v),0]);
 }
 for(let [x,y] of [[618,736],[1354,736]]){
  const u=[x,0],v=[y,0];p.push([u,v,1],[sub(B,u),sub(B,v),1]);
 }
 p.push([[855,0],[1236,0],1],[[1617,0],[1236,0],1]);
 for(let x of [2250,3722])for(let y of [2750,3722])p.push([[x,0],[y,0],0]);
 for(let [x,y] of [[250,0],[-250,0],[0,250],[0,-250]])p.push([[2986,x],[3236,y],1]);
 for(let i=0;i<3;i++)for(let j=0;j<5;j++)p.push([[2722+500*i,0],[250+500*j,0],0]);
 for(let i=0;i<4;i++)for(let j=0;j<3;j++)p.push([[250+500*i,0],[2722+500*j,0],0]);
 let pairs=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,250]:[250,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[250,250]:[500,0],v2=t!==f?[500,250]:[0,500];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:S[0]/500,pairs,tangent,touch};
}
console.log(JSON.stringify(cross53(),null,2));
