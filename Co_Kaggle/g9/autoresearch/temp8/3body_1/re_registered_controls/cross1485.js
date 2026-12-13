function cross1485(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),rt=([a,b])=>[3*b,a];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>3*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,W=[1940,0],H=[1540,0],p=[];
 for(let [x,y] of [[0,0],[668,0],[1140,0],[1540,0],[0,740]]){
  const u=[x+200,0],v=[y+200,0];p.push([u,v,0],[sub(W,u),sub(H,v),0]);
 }
 for(let [u,v] of [[[500,15],[385,100]],[[792,0],[1040,-100]]])p.push([u,v,1],[sub(W,u),sub(H,v),1]);
 let tangent=0,touch=0,pairs=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[100,100]:[200,0];
  for(let d of [x,y,sub(W,x),sub(H,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[300,100]:[400,0],v2=t!==f?[600,200]:[800,0];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,rt(dy))),v2),sub(abs(sub(rt(dx),dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:W[0]/400,H:H[0]/400,pairs,tangent,touch};
}
console.log(JSON.stringify(cross1485(),null,2));
