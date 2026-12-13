function room333(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,A=[32,22],W=[44,22],O=[64,0],B=[8,2],midB=[4,1];
 let reports=[];
 for(const sign of [-1,1]){
 const p=[];
 for(let i=0;i<7;i++)for(let j=0;j<7-i;j++)for(let m of [0,1])for(let n of [0,1]){
   const x=[4*i+2,0],y=[4*j+2,0];p.push([m?sub(A,x):x,n?sub(A,y):y,0]);
 }
 for(let i=-5;i<=5;i++)for(let j=-5;j<=5;j++)if(i!==5||j!==5)p.push([[16,11+2*(i-j)],[16,11+2*(i+j)],1]);
 p.push([sign>0?[26,4]:[6,18],[30,22],0]);
 for(let m of [0,1])for(let n of [0,1])p.push([add(O,m?sub(B,[2,0]):[2,0]),add(O,n?sub(B,[2,0]):[2,0]),0]);
 p.push([add(O,midB),add(O,midB),1]);
 for(let i=0;i<16;i++)for(let j=0;j<3;j++){
   let x=[4*i+2,0],y=add(A,[4*j+2,0]);if(i!==15||j!==0)p.push([x,y,0]);p.push([y,x,0]);
 }
 let tangent=0,touch=0,pairs=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let d of [x,y,sub(W,x),sub(W,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error("wall");if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[2,2]:[4,0],v2=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 reports.push({sign,count:p.length,W:W[0]/4+W[1]/(2*Math.SQRT2),pairs,tangent,touch});
 }
 return reports;
}
console.log(JSON.stringify(room333(),null,2));
