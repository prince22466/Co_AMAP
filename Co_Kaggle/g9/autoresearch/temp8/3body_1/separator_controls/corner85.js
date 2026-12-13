function corner85(){
const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b));
function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
const abs=x=>sg(x)<0?neg(x):x,S=[794,0],p=[];
for(let i=-3;i<=3;i++)for(let j=-3;j<=3;j++)p.push([[397,40*(i-j)],[397,40*(i+j)]]);
for(let j=0;j<3;j++)for(let t=-j;t<=j;t++)for(let sx of [1,-1])for(let sy of [1,-1])p.push([[397,40*sx*(j-6-t)],[397,40*sy*(j-6+t)]]);
let pairs=0,tangent=0,touch=0;
for(let i=0;i<p.length;i++){
 const [x,y]=p[i],e=[0,40];
 for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${i}`);if(!sign)touch++;}
 for(let j=0;j<i;j++){
  const [u,v]=p[j],dx=sub(x,u),dy=sub(y,v);
  const a=sg(sub(abs(add(dx,dy)),[0,80])),b=sg(sub(abs(sub(dx,dy)),[0,80]));
  if(a<0&&b<0)throw Error(`collision ${i} ${j}`);if(a<=0&&b<=0)tangent++;pairs++;
 }
}
return {count:p.length,W:S[0]/80,pairs,tangent,touch};
}
console.log(JSON.stringify(corner85(),null,2));
