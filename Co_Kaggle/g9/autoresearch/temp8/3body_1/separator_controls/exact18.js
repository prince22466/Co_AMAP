function exactN18(){
 const a=([x,y],[u,v])=>[x+u,y+v],n=([x,y])=>[-x,-y],s=(x,y)=>a(x,n(y));
 function sg([x,y]){if(!x)return Math.sign(y);if(!y||x*y>0)return Math.sign(x);return x*x>2*y*y?Math.sign(x):Math.sign(y);}
 const ab=x=>sg(x)<0?n(x):x,S=[8,8],p=[];
 for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)if(i!==1||j!==1){const x=[4*i+2,0],y=[4*j+2,0];p.push([x,s(S,y),0],[s(S,x),y,0]);}
 p.push([[2,0],[2,0],0],[s(S,[2,0]),s(S,[2,0]),0]);
 for(let m of [-1,1])p.push([[4,4+2*m],[4,4],1],[[4,4],[4,4+2*m],1],[[4,4+3*m],[4,4+3*m],1]);
 let pairs=0,walls=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
 const [x,y,t]=p[i],e=t?[0,2]:[2,0];
 for(let z of [x,y,s(S,x),s(S,y)]){let g=sg(s(z,e));if(g<0)throw Error(`wall ${i}`);if(!g)touch++;walls++;}
 for(let j=0;j<i;j++){
 const [u,v,f]=p[j],dx=s(x,u),dy=s(y,v),h=t!==f?[2,2]:[4,0],k=t!==f?[4,2]:[0,4];
 const gs=[...(t===0||f===0?[s(ab(dx),h),s(ab(dy),h)]:[]),...(t||f?[s(ab(a(dx,dy)),k),s(ab(s(dx,dy)),k)]:[])].map(sg);
 if(gs.every(x=>x<0))throw Error(`collision ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
 }}
 return {count:p.length,W:2+2*Math.SQRT2,pairs,walls,tangent,touch};
}
console.log(JSON.stringify(exactN18(),null,2));
