function exactN489(){
 const plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[48,30],out=[];
 for(let mode of [0,1]){
 const p=[],moved=new Map(),turn=(x,y,j)=>[[x,y],[-y,x],[-x,-y],[y,-x]][j];
 if(mode)for(let k=0;k<4;k++){
  for(let i of [6,7]){const pt=turn(i,5,k).join(",");const s=turn(1,0,k);if(moved.has(pt))throw Error("alias");moved.set(pt,[s,[16,-11]]);}
  for(let i=-7;i<=1;i++){const pt=turn(i,2,k).join(",");const s=turn(-1,0,k);if(moved.has(pt))throw Error("alias");moved.set(pt,[s,[-4,3]]);}
 }
 for(let i=0;i<11;i++)for(let j=0;j<11-i;j++)for(let m of [0,1])for(let n of [0,1]){
  const x=[4*i+2,0],y=[4*j+2,0];p.push([m?sub(S,x):x,n?sub(S,y):y,0]);
 }
 for(let i=-7;i<=7;i++)for(let j=-7;j<=7;j++){
  const [[u,v],[a,b]]=moved.get(`${i},${j}`)||[[0,0],[0,0]];
  p.push([[24+a*(u-v),15+2*(i-j)+b*(u-v)],[24+a*(u+v),15+2*(i+j)+b*(u+v)],1]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[2,2]:[4,0],v2=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j} ${gs}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({mode,count:p.length,shifted:moved.size,W:12+15*Math.SQRT1_2,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN489(),null,2));
