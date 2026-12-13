function exactN104(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[40,2],p=[];
 const P=[1,1,2,3,3,6,6,7,8,8],Q=[1,1,4,4,5,6,6,9,9,10];
 for(let i=0;i<10;i++)for(let j=0;j<10;j++)p.push([[4*i+2,i>=P[j]?2:0],[4*j+2,j>=Q[i]?2:0],0]);
 for(let [x,y] of [[1,1],[3,4],[6,6],[8,9]])p.push([[4*x,1],[4*y,1],1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[2,2]:[4,0],v2=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:10+Math.SQRT1_2,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN104(),null,2));
