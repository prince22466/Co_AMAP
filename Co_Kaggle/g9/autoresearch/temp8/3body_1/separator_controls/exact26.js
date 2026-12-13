function exactN26(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[14,6],p=[];
 for(let m of [0,1])for(let n of [0,1]){
  const h=n?2:3;
  for(let i=0;i<h;i++)for(let j=0;j<h-i;j++){if(!n&&i===2&&j===0)continue;const x=[4*i+2,0],y=[4*j+2,0];p.push([m?sub(S,x):x,n?sub(S,y):y,0]);}
 }
 const U=[7,3],V=[9,3],J=[3,3];
 for(let [x,y] of [[0,0],[4,0],[-4,0],[2,2],[2,-2],[-2,2],[-2,-2]])p.push([add(U,[0,x]),add(V,[0,y]),1]);
 p.push([U,add(V,J),0],[U,sub(V,J),0],[U,sub(sub(V,J),[4,0]),0]);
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
 return {count:p.length,W:3.5+3/Math.SQRT2,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN26(),null,2));
