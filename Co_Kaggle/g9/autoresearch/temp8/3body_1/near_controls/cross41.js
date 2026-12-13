function cross41(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[554,0],pts=[];
 const room=(swap,ox,oy)=>{for(const x of [40,274])for(const y of [40,194]){
   pts.push([[ox+(swap?y:x),0],[oy+(swap?x:y),0],0]);
 }for(let [x,y] of [[40,0],[0,40],[-40,0],[0,-40]]){
   pts.push([[ox+(swap?117:157),swap?y:x],[oy+(swap?157:117),swap?x:y],1]);
 }};
 room(false,0,0);room(true,320,240);
 for(let i=0;i<4;i++)for(let j=0;j<4;j++)pts.push([[80*i+40,0],[274+80*j,0],0]);
 for(let i=0;i<3;i++)for(let j=0;j<3;j++)pts.push([[354+80*i,0],[40+80*j,0],0]);
 let collisions=[],walls=0,pairs=0,touch=0;
 for(let i=0;i<pts.length;i++){
  const [x,y,t]=pts[i],e=t?[0,40]:[40,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=pts[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[40,40]:[80,0],v2=t!==f?[80,40]:[0,80];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))collisions.push({i,j,absoluteScaledGaps:[abs(dx),abs(dy)]});pairs++;
  }
 }
 if(collisions.length!==1)throw Error("expected one collision");
 return {nominal:pts.length,W:S[0]/80,pairs,walls,touch,collisions,legalAfterEitherRemoval:pts.length-1};
}
console.log(JSON.stringify(cross41(),null,2));
