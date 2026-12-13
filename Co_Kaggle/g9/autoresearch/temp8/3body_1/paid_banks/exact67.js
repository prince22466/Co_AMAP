function exactN67(){
 const a=([x,y],[u,v])=>[x+u,y+v],n=([x,y])=>[-x,-y],s=(x,y)=>a(x,n(y));
 function sg([x,y]){if(!x)return Math.sign(y);if(!y||x*y>0)return Math.sign(x);return x*x>2*y*y?Math.sign(x):Math.sign(y);}
 const ab=x=>sg(x)<0?n(x):x,S=[32,2],out=[];
 for(let ks of [[2,2,2],[2,5],[5,2],[8]]){
 const p=[];
 for(let i=0;i<8;i++)for(let j=0;j<8;j++)if(i!==j)p.push([[4*i+2,i>j?2:0],[4*j+2,i<j?2:0],0]);
 let q=0;
 for(let h of ks){
  p.push([[4*q+2,0],[4*q+2,0],0],[[4*(q+h-1)+2,2],[4*(q+h-1)+2,2],0]);
  for(let k=0;k<({2:1,5:5,8:9}[h]);k++)p.push([[4*(q+1),1+2*k],[4*(q+1),1+2*k],1]);
  q+=h;
  if(q<8){p.push([[4*q+2,2],[4*q+2,0],0]);q++;}
 }
 let pairs=0,walls=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let z of [x,y,s(S,x),s(S,y)]){let g=sg(s(z,e));if(g<0)throw Error(`wall ${i}`);if(!g)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=s(x,u),dy=s(y,v),h=t!==f?[2,2]:[4,0],k=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[s(ab(dx),h),s(ab(dy),h)]:[]),...(t||f?[s(ab(a(dx,dy)),k),s(ab(s(dx,dy)),k)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({modules:ks,count:p.length,nD:p.filter(x=>x[2]).length,W:8+Math.SQRT1_2,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN67(),null,2));
