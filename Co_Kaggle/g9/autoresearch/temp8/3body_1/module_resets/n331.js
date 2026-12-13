function exactN331(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[144,4],out=[];
 for(let mode of [0,1,2]){
 const p=[];
 for(let [k,o,r] of [[5,0,2],[12,6,7]]){
  const A=[8*k,4],O=[8*o,0];
  for(let i=0;i<k-1;i++)for(let j=0;j<k-1-i;j++){
   const x=[8*i+4,0],y=[8*j+4,0];p.push([add(O,x),add(O,sub(A,y)),0],[add(O,sub(A,x)),add(O,y),0]);
  }
  if(mode===0||o===0){const t=add(O,[4,0]);p.push([t,t,0]);}
  if(mode===0||o===6){const t=add(O,sub(A,[4,0]));p.push([t,t,0]);}
  for(let j=-r;j<=r;j++){
   const t=add(O,add(hf(A),[0,4*j]));p.push([t,t,1]);
  }
 }
 for(let i=0;i<6;i++)for(let j=0;j<13;j++){
  const x=[4+8*i,0],y=[44+8*j,4],c=i===5&&j===0;
  if(!c)p.push([x,y,0]);if(!c||mode===0)p.push([y,x,0]);
 }
 if(mode){
  const a=[20,10],b=[96,-26],m=hf(add(a,b)),l=add(a,[0,4]),h=sub(b,[0,4]);
  p.push([l,l,1],[m,m,mode===1?0:1],[h,h,1]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,4]:[4,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[4,4]:[8,0],v2=t!==f?[8,4]:[0,8];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({mode,count:p.length,W:18+Math.SQRT1_2,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN331(),null,2));
