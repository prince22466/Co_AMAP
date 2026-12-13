function exactN56Control(){
 const M=2400,w=19104,H=w/2,c=2304,s=672,p=[];
 for(let j=-2;j<=2;j++)for(let i=0;i<8;i++){
  const k=2*i-7;p.push([c*k/2,s*k/2+2500*j,c,s]);
 }
 for(let j=0;j<=1;j++)for(let i=0;i<(j?1:5);i++){
  const x=-H+M*i+M/2,y=H-M*j-M/2;
  p.push([x,y,M,0],[-x,-y,M,0]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 const dot=(x,y,a,b)=>x*a+y*b;
 for(let i=0;i<p.length;i++){
  const [x,y,a,b]=p[i],e=(a+b)/2;
  for(let z of [x,y,-x,-y]){const g=H-z-e;if(g<0)throw Error(`wall ${i}`);if(!g)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,c,s]=p[j],dx=x-u,dy=y-v;
   const gs=[[a,b,c,s],[-b,a,c,s],[c,s,a,b],[-s,c,a,b]].map(([X,Y,C,S])=>2*Math.abs(dot(dx,dy,X,Y))-(M*M+Math.abs(dot(X,Y,C,S))+Math.abs(dot(X,Y,-S,C))));
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:w/M,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN56Control(),null,2));
