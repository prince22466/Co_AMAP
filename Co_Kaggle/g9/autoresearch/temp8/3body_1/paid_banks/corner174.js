function corner174(){
const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
const abs=x=>sg(x)<0?neg(x):x,S=[27358,0],out=[];
for(let r of [1,2]){
 let p=[],k=13679+1000*r;
 for(let a=0;a<8;a++)for(let b=0;b<8;b++)p.push([[k,1000*(a-b)],[k,1000*(a+b-7)],1]);
 for(let [m,n,h] of [[0,0,7+r],[0,1,7],[1,0,7],[1,1,7-r]])for(let i=0;i<h;i++)for(let j=0;j<h-i;j++){
  const clip=(i,j)=>j<2&&i>=h-j-Math.max(0,1+r-2*j);
  if(!m&&!n&&(clip(i,j)||clip(j,i)))continue;
  const x=[2000*i+1000,0],y=[2000*j+1000,0];p.push([m?sub(S,x):x,n?sub(S,y):y,0]);
 }
 let pairs=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${r} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({r,count:p.length,W:S[0]/2000,pairs,tangent,touch});
}
return out;
}
console.log(JSON.stringify(corner174(),null,2));
