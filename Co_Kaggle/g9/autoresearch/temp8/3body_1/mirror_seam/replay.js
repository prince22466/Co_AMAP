const fs=require('node:fs');
function seamCheck(csv){
const L=new Map(csv.trim().split(/\r?\n/).slice(1).map(l=>l.split(",").map(Number))),result=[];
for(let q=1;q<=15;q++){
 const k=2*q+1,W=140*k+120,b=k-2,ps=[];
 for(let i=0;i<k;i++)for(let j=0;j<k;j++){
  const t=i+2*j;
  if(t<=b||t>=b+4){const d=t<=b?0:120;ps.push([70+140*i+d,70+140*j+d,0]);}
 }
 for(let r=0;r<4;r++)for(let l=r===0?-1:0;l<=(r===3?q:q-1);l++)ps.push([399-84*r+280*l,98+140*(q-1)+112*r-140*l,1]);
 if(ps.length!==k*k+q)throw Error("count");
 let min=Infinity,tangent=0,pairs=0;
 for(let i=0;i<ps.length;i++){
  const [x,y,t]=ps[i],hw=t?98:70;
  min=Math.min(min,x-hw,y-hw,W-x-hw,W-y-hw);
  for(let j=0;j<i;j++){
   const [u,v,s]=ps[j],X=x-u,Y=y-v,ax=t!==s?168:140,H=t!==s?840:700;
   const gap=Math.max(...(t===0||s===0?[5*(Math.abs(X)-ax),5*(Math.abs(Y)-ax)]:[]),...(t||s?[Math.abs(4*X+3*Y)-H,Math.abs(-3*X+4*Y)-H]:[]));
   if(gap<0)throw Error(`overlap ${k} ${i},${j}`);
   min=Math.min(min,gap);if(!gap)tangent++;pairs++;
  }
 }
 if(min<0)throw Error("wall");
 result.push({k,n:ps.length,W:W/140,pairs,tangent,min,s13:L.get(ps.length),widthDelta:W/140-L.get(ps.length)});
}
return result;
}
console.log(JSON.stringify(seamCheck(fs.readFileSync(process.argv[2]||'../inputs/s13_scalar_spans_only.csv','utf8')),null,2));
