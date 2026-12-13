function exact170(){
 const plus=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>plus(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[27114,0],L=[10000,5000],o=sub(S,L),p=[];
 for(let room of [0,1]){
  const R=room?o:[0,0];
  for(let i=0;i<4;i++)for(let j=0;j<4-i;j++)for(let m of [0,1])for(let n of [0,1]){
   if((!room&&m&&n)||(room&&!m&&!n))continue;
   const x=[2000*i+1000,0],y=[2000*j+1000,0];p.push([plus(R,m?sub(L,x):x),plus(R,n?sub(L,y):y),0]);
  }
  for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++)p.push([plus(R,[5000,2500+1000*(i-j)]),plus(R,[5000,2500+1000*(i+j)]),1]);
 }
 for(let a=0;a<5;a++)for(let b=0;b<5;b++){const x=[2000*a+1000,0],y=[18114+2000*b,0];p.push([x,y,0],[y,x,0]);}
 for(let i of [-.5,.5])for(let j=-2;j<=2;j++)p.push([[13557,1000*(i-j)],[13557,1000*(i+j)],1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(plus(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:S[0]/2000,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exact170(),null,2));
