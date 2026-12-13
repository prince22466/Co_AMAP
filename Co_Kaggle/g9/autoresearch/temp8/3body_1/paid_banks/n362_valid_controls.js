function exactN362(mode){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),times=([a,b],n)=>[a*n,b*n];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[120,136],M=[60,68],B=[60,-28],D=[0,8],ad=[-28,20],p=[];
 function bank(n,m,x,y){p.push({p:[n?sub(S,x):x,m?sub(S,y):y,0],id:`bank-${n}${m}-${x}-${y}`});}
 for(let m of [0,1])for(let n of [0,1]){
 for(let i=0;i<10;i++)for(let j=0;j<10-i;j++)if(!(i===9||j===9||(mode===0&&i===8&&j===1)))bank(m,n,[16*i+8,0],[16*j+8,0]);
 }
 for(let i=0;i<12;i++)for(let j=0;j<12;j++){
  if((i===0||i===11)&&(j===0||j===11))continue;
  const u=i===0||j===11?-1:i===11||j===0?1:0,v=i===0?2:i===11?-2:0;
  p.push({p:[add(add(M,times(D,i-j)),times(ad,u-v)),add(add(B,times(D,i+j+1)),times(ad,u+v)),1],id:`D-${i}-${j}`});
 }
 function ret(x,y,id){p.push({p:[x,y,0],id});}
 for(let m of [0,1]){
  const y=m?sub(S,[8,0]):[8,0],z=m?sub(S,[24,0]):[24,0];
  ret(M,y,`retTop${m}`);if(mode===0){ret(sub(M,[8,0]),z,`retTop${m}L`);ret(add(M,[8,0]),z,`retTop${m}R`);}else ret(M,z,`retTop${m}in`);
  ret(y,M,`retSide${m}`);ret(z,M,`retSide${m}in`);
 }
 let pairs=0,touch=0,tangent=0,walls=0,errors=[];
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i].p,e=t?D:[8,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)errors.push(["wall",p[i].id,d]);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j].p,dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[8,8]:[16,0],v2=t!==f?[16,8]:[0,16];
   const g=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])],gs=g.map(sg);
   if(gs.every(x=>x<0))errors.push(["SAT",p[i].id,p[j].id,g]);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 return {count:p.length,W:S[0]/16+S[1]*Math.SQRT2/16,pairs,walls,tangent,touch,errors};
}
console.log(JSON.stringify([exactN362(0),exactN362(1)],null,2));
