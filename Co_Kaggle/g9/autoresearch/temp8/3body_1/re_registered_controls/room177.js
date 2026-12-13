const fs=require('node:fs');
function room177(csv){
 const spans=new Map(csv.trim().split(/\r?\n/).slice(1).map(l=>l.split(",").map(Number)));
 // Coordinates are S=a+b√2, in units of one half.
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),double=([a,b])=>[2*a,2*b];
 function sgn([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sgn(x)<0?neg(x):x,a=[8,4],W=[22,4],s=[14,0];
 let pts=[];
 for(let [sx,sy] of [[0,0],[1,1]]){
  let x0=sx?s:[0,0],y0=sy?s:[0,0];
  for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)for(let M of [0,1])for(let N of [0,1]){
    let x=[2*i+1,0],y=[2*j+1,0];pts.push([add(x0,M?sub(a,x):x),add(y0,N?sub(a,y):y),0]);
  }
  for(let u of [-3,-1,1,3])for(let v of [-3,-1,1,3])
    pts.push([add(x0,[4,2+(u-v)/2]),add(y0,[4,2+(u+v)/2]),1]);
 }
 for(let i=0;i<7;i++)for(let j=0;j<7;j++){
  const x=[2*i+1,0],y=add(a,[2*j+1,0]);if(!(i===6&&j===0))pts.push([x,y,0]);pts.push([y,x,0]);
 }
 let tangent=0,touch=0,pairs=0;
 for(let i=0;i<pts.length;i++){
  const [x,y,t]=pts[i],e=t?[0,1]:[1,0];
  for(let d of [x,y,sub(W,x),sub(W,y)]){let sign=sgn(sub(d,e));if(sign<0)throw Error("wall");if(!sign)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=pts[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1,1]:[2,0],v2=t!==f?[2,1]:[0,2];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sgn);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 if(pts.length!==177)throw Error("count");
 let tested=0,best=-Infinity,gain=0;
 for(let p=2;p<=31;p++)for(let q=p,k=p+q+1;k<=31;q++,k++){
  for(let i=1;i<=2*p;i++)for(let j=1;j<=2*q;j++){
   let wa=spans.get(p*p+i),wb=spans.get(q*q+j),delta=Math.max(wa-p,wb-q),n=k*k+i+j;
   if(delta>=1||n>1000)continue;
   tested++;
   let g=(spans.get(n)-k-delta)/Math.sqrt(n);
   best=Math.max(best,g);if(g>1e-8)gain++;
  }
 }
 return {count:pts.length,W:W[0]/2+W[1]/Math.SQRT2,pairs,tangent,touch,roomPrices:{tested,best,gain}};
}
console.log(JSON.stringify(room177(fs.readFileSync(process.argv[2]||'../inputs/s13_scalar_spans_only.csv','utf8')),null,2));
