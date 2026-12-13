function exactN336(){
 const plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[800,2100],out=[];
 for(let mode of [0,1]){
 const p=[];
 for(let m of [0,1])for(let n of [0,1]){
 const h=m===n?15:3;
 for(let i=0;i<h;i++)for(let j=0;j<h-i;j++){const x=[200*i+100,0],y=[200*j+100,0];p.push([m?sub(S,x):x,n?sub(S,y):y,0]);}
 }
 for(let i of [-1.5,-.5,.5,1.5])for(let j=-10;j<=10;j++){
  const u=100*i+(mode&&Math.abs(j)===10?Math.sign(i):0),v=100*j+(mode&&Math.abs(j)===10&&Math.abs(i)===.5?Math.sign(j):0);
  p.push([[400,1050+u-v],[400,1050+u+v],1]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,100]:[100,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[100,100]:[200,0],v2=t!==f?[200,100]:[0,200];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({mode,count:p.length,W:S[0]/200+S[1]*Math.SQRT2/200,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN336(),null,2));
