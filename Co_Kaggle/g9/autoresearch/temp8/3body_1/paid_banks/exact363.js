function exactN363(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,out=[];
 for(let mode of [0,1]){
 let p=[],S=mode?[60,10]:[56,10];
 function bank(L,Ox,Oy,n,m,t){
 for(let i=0;i<t;i++)for(let j=0;j<t-i;j++){const x=[4*i+2,0],y=[4*j+2,0];p.push([add(Ox,n?sub(L,x):x),add(Oy,m?sub(L,y):y),0]);}
 }
 if(!mode){
 const L=[20,10];
 for(let off of [[0,0],[36,0]]){
 for(let x of [0,1])for(let y of [0,1])bank(L,off,off,x,y,4);
 for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++)p.push([add(off,[10,5+2*(i-j)]),add(off,[10,5+2*(i+j)]),1]);
 }
 for(let i=0;i<9;i++)for(let j=0;j<9;j++){const x=[4*i+2,0],y=[22+4*j,10];if(i!==8||j!==0)p.push([x,y,0]);p.push([y,x,0]);}
 }else{
 for(let x of [0,1])for(let y of [0,1])bank(S,[0,0],[0,0],x,y,x===y?4:14);
 for(let i=-9;i<=9;i++)for(let j=-2;j<=2;j++)p.push([[30,5+2*(i-j)],[30,5+2*(i+j)],1]);
 }
 for(let k=mode?18:17;k<=18;k++){
  for(let i=0;i<k;i++)p.push([add(S,[2,0]),[4*i+2,0],0]);
  for(let i=0;i<=k;i++)p.push([[4*i+2,0],add(S,[2,0]),0]);
  S=add(S,[4,0]);
 }
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,2]:[2,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[2,2]:[4,0],v2=t!==f?[4,2]:[0,4];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 out.push({mode,count:p.length,W:S[0]/4+S[1]*Math.SQRT2/4,pairs,walls,tangent,touch});
 }
 return out;
}
console.log(JSON.stringify(exactN363(),null,2));
