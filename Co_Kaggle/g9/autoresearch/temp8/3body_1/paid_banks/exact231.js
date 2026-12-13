function exactN231(turn=false){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[60,2],p=[];
 function up(x,y){p.push([x,y,0]);}
 function half(h){return [2*h,1];}
 function grid(x,y,w,h){for(let i=0;i<w;i++)for(let j=0;j<h;j++)up(add(x,[4*i+2,0]),add(y,[4*j+2,0]));}
 function room5(x,y){for(let u of [[2,0],[6,2]])for(let v of [[2,0],[6,2]])up(add(x,u),add(y,v));p.push([add(x,[4,1]),add(y,[4,1]),1]);}
 let A=[20,2],B=half(5);
 for(let i=0;i<4;i++)for(let j=0;j<4-i;j++){
  const x=[4*i+2,0],y=[4*j+2,0];up(x,sub(A,y));up(sub(A,x),y);
 }
 if(!turn){up([2,0],[2,0]);up(sub(A,[2,0]),sub(A,[2,0]));}
 for(let i=turn?-3:-2;i<=(turn?3:2);i++)p.push([add(B,[0,2*i]),add(B,[0,2*i]),1]);
 let k=5,r=5,counts=[p.length];
 for(let direction of ["Y","X","Y","X"]){
  if(direction==="Y"){
   room5([4*k,0],[4*(r+1),0]);
   grid([0,0],[4*r,2],k,3);grid([4*k,2],[0,0],2,r+1);k+=2;r+=3;
  }else{
   room5([4*(k+1),0],[4*r,0]);
   grid([0,0],[4*r,2],k+1,2);grid([4*k,2],[0,0],3,r);k+=3;r+=2;
  }
  counts.push(p.length);
 }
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
 return {count:p.length,W:15+Math.SQRT1_2,pairs,walls,tangent,touch,counts};
}
console.log(JSON.stringify([exactN231(),exactN231(true)],null,2));
