function exact148(){
 const plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[14,8],p=[];
 for(let i=0;i<6;i++)for(let j=0;j<6-i;j++)for(let m of [0,1])for(let n of [0,1]){
  const x=[2*i+1,0],y=[2*j+1,0];p.push([m?sub(S,x):x,n?sub(S,y):y,0]);
 }
 for(let i=0;i<8;i++)for(let j=0;j<8;j++)p.push([[7,4+i-j],[7,4+i+j-7],1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1]:[1,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1,1]:[2,0],v2=t!==f?[2,1]:[0,2];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:S[0]/2+S[1]/Math.SQRT2,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exact148(),null,2));
