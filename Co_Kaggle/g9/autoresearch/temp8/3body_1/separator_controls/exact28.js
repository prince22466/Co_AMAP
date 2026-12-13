function exact28(){
const M=8,plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b)),timesD=([a,b])=>[b,a/2];
function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
const abs=x=>sg(x)<0?neg(x):x,H=[12,8],d=[0,4],out=[];
for(let mode of [0,1]){
const p=[];
for(let i=0;i<2;i++)for(let j=0;j<2-i;j++)for(let m of [-1,1])for(let n of [-1,1]){
 const x=sub(H,[8*i+4,0]),y=sub(H,[8*j+4,0]);p.push([m===1?x:neg(x),n===1?y:neg(y),0]);
}
function uv(u,v,a){p.push([timesD(sub(u,v)),timesD(plus(u,v)),a]);}
for(let s of [-1,1])for(let t of [-1,1])uv([4*s,0],[4*t,0],1);
let rho=mode?[8,-4]:[0,0],F=[[12,0],plus([4,0],rho)],G=[[12,0],plus([-4,0],rho)],P=[sub(plus([8,0],d),rho),plus(plus([8,0],d),rho)];
for(let [z,t] of [[F,1],[G,1],[P,0]]){let [u,v]=z;for(let i=0;i<4;i++){uv(u,v,t);[u,v]=[neg(v),u];}}
let pairs=0,walls=0,touch=0,tangent=0;
for(let i=0;i<p.length;i++){
 const [x,y,t]=p[i],e=t?d:[4,0];
 for(let z of [x,y,neg(x),neg(y)]){let sign=sg(sub(sub(H,z),e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
 for(let j=0;j<i;j++){
  const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
  const v1=t!==f?[4,4]:[8,0],v2=t!==f?[8,4]:[0,8];
  const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
  if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
 }
}
out.push({mode,count:p.length,W:3+2*Math.SQRT2,pairs,walls,tangent,touch});
}
return out;
}
console.log(JSON.stringify(exact28(),null,2));
