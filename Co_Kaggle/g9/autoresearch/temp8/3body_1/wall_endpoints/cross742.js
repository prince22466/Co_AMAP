function cross742(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,k=27,W=[2*k-1,2],pts=[];
 for(let i=1;i<k;i++)for(let j=0;j<k-i;j++){
  const x=[2*i-1,0],y=[2*i+2*j,2];pts.push([x,y,0],[y,x,0]);
 }
 for(let i=0;i<k;i+=2){
  pts.push([[2*i+1,0],[2*i,2],0]);
  if(i<k-1)pts.push([[2*i+2,1],[2*i+3,0],1],[[2*i+2,2],[2*i+3,1],1]);
 }
 let tangent=0,touch=0,pairs=0;
 for(let i=0;i<pts.length;i++){
  const [x,y,t]=pts[i],e=t?[0,1]:[1,0];
  for(let d of [x,y,sub(W,x),sub(W,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error("wall");if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=pts[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1,1]:[2,0],v2=t!==f?[2,1]:[0,2];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:pts.length,W:W[0]/2+W[1]/Math.SQRT2,pairs,tangent,touch};
}
console.log(JSON.stringify(cross742(),null,2));
