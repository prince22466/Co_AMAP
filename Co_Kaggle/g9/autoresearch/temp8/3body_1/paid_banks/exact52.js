function exact52(){
 const plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[28,2],p=[];
 for(let i=0;i<6;i++)for(let j=0;j<6-i;j++){let x=[4*i+2,0],y=[4*j+2,0];p.push([x,y,0],[sub(S,x),sub(S,y),0]);}
 p.push([[2,0],sub(S,[2,0]),0],[sub(S,[2,0]),[2,0],0]);
 for(let v=-7;v<=7;v+=2)p.push([[14,1-v],[14,1+v],1]);
 let pairs=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[2,2]:[4,0],v2=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:S[0]/4+S[1]/(2*Math.SQRT2),pairs,tangent,touch};
}
console.log(JSON.stringify(exact52(),null,2));
