function exactN628(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[176,20],p=[],mode=628;
 const O=[[0,9],[8,0],[17,17]],X=[...Array(8).fill(12),8,...Array(8).fill(4),...Array(8).fill(21)],Y=[...Array(8).fill(13),...Array(8).fill(4),17,...Array(8).fill(21)];
 for(let [a,b] of O)for(let r=-2;r<=2;r++)for(let s=-2;s<=2;s++)p.push([[8*a+20,10+4*(r-s)],[8*b+20,10+4*(r+s)],1]);
 for(let i=0;i<25;i++)for(let j=0;j<25;j++)if(!O.some(([a,b])=>Math.abs(2*i-2*a-7)+Math.abs(2*j-2*b-7)<=6))p.push([add([8*i+4,0],i>=X[j]?[-24,20]:[0,0]),add([8*j+4,0],j>=Y[i]?[-24,20]:[0,0]),0]);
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
 return {count:p.length,W:22+5*Math.SQRT1_2,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN628(),null,2));