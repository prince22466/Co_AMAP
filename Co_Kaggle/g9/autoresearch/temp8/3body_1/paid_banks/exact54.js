function exactFull54(){
 const D=10n**24n, primes=[2n,1000081n],zero=[0n,0n,0n,0n,1n],one=[1n,0n,0n,0n,1n];
 function gcd(a,b){if(a<0n)a=-a;while(b){let c=a%b;a=b;b=c}return a<0n?-a:a;}
 function E(A){let g=A.reduce(gcd,0n);if(g===0n)throw Error('zero denom');return A.map(x=>x/g);}
 const K=(a,b=1)=>[BigInt(a),0n,0n,0n,BigInt(b)];
 const add=(a,b)=>E([a[0]*b[4]+b[0]*a[4],a[1]*b[4]+b[1]*a[4],a[2]*b[4]+b[2]*a[4],a[3]*b[4]+b[3]*a[4],a[4]*b[4]]);
 const neg=a=>[-a[0],-a[1],-a[2],-a[3],a[4]],sub=(a,b)=>add(a,neg(b));
 function mul(a,b){let v=[0n,0n,0n,0n,a[4]*b[4]];for(let i=0;i<4;i++)for(let j=0;j<4;j++){let q=a[i]*b[j],mask=i&j;if(mask&1)q*=primes[0];if(mask&2)q*=primes[1];v[i^j]+=q}return E(v);}
 function floorRt(n){let low=0n,high=(n+1n)*D;while(high-low>1n){let m=(low+high)>>1n;if(m*m<=n*D*D)low=m;else high=m;}return low;}
 const lower=[D,floorRt(2n),floorRt(1000081n),floorRt(2000162n)];
 function sign(a){if(a.slice(0,4).every(x=>x===0n))return 0;let lo=0n,hi=0n;for(let i=0;i<4;i++){const k=a[i],l=lower[i],u=l+(i===0?0n:1n);lo+=k*(k>=0n?l:u);hi+=k*(k>=0n?u:l);}if(lo>0n)return 1;if(hi<0n)return -1;throw Error("unresolved algebraic sign");}
 const ab=a=>sign(a)<0?neg(a):a,half=a=>mul(a,K(1,2)),d=[0n,1n,0n,0n,2n],W0=add(K(13,2),mul(K(2),d)),W1=add(K(6),mul(K(8,3),d)),tau=K(9,1000),cQ=[0n,0n,1000n,0n,1000081n],out=[];
 for(let mode=0;mode<3;mode++){
 const W=mode===0?W0:mode===1?W1:sub(W0,K(1,250)),h=sub(W,K(7)),a=sub(h,d),b=add(K(5),a),p=[];
 function up(x,y){p.push([add(x,K(1,2)),add(y,K(1,2)),one,zero]);}
 function far(i){return sub(W,K(1+i));}
 for(let i=0;i<6;i++)for(let j=0;j<6-i;j++){if(mode===2&&i+j===5&&[1,3,5].includes(j-i))up(far(j),far(i));else up(K(i),K(j));}
 for(let i=0;i<5;i++)for(let j=0;j<5-i;j++)up(far(i),far(j));
 up(zero,far(0));up(far(0),zero);
 function tilt(t,V,yaw=false){const f=yaw?mul(d,cQ):d; p.push([half(sub(add(W,t),V)),half(add(add(W,t),V)),yaw?mul(f,sub(one,tau)):d,yaw?mul(f,add(one,tau)):d]);}
 const P=[neg(a),add(neg(a),mul(K(2),d))],Q=[sub(add(one,a),mul(K(2),d)),add(one,a)];
 if(mode===0)for(let j=0;j<8;j++)for(let s of [-1,1])tilt(add(K(1,2),mul(K(s),d)),mul(K(2*j-7),d));
 if(mode===1){const vs=[sub(K(3,2),d),add(K(3,2),d),sub(b,mul(K(2),d)),b];for(let j=0;j<4;j++)for(let s of [-1,1])for(let t of(j===0||j===3?P:Q))tilt(t,mul(K(s),vs[j]));}
 if(mode===2){
 const g=mul(d,sub(mul(add(one,mul(K(2),tau)),cQ),one)),z=add(add(neg(b),mul(K(8),d)),mul(K(2),g));
 const V=[neg(b),add(neg(b),mul(K(2),d)),add(add(neg(b),mul(K(4),d)),g),add(add(neg(b),mul(K(6),d)),mul(K(2),g))];
 for(let j of [0,1,3])for(let t of(j===1?Q:P)){tilt(t,V[j]);if(j!==3)tilt(neg(t),neg(V[j]));}
 for(let s of [-1,1]){const dd=mul(mul(K(s),d),cQ),t=add(add(K(1,2),mul(tau,sub(K(-5,2),V[2]))),dd),v=add(V[2],mul(tau,dd));tilt(t,v,true);tilt(neg(t),neg(v),true);}
 tilt(mul(K(-2),d),sub(mul(K(2),d),z));tilt(zero,z);
 }
 const dot=(x,y,a,b)=>add(mul(x,a),mul(y,b));
 let pairs=0,touch=0,tangent=0;
 for(let i=0;i<p.length;i++){
  const [x,y,a,b]=p[i],e=half(add(a,b));
  for(let z of [x,y,sub(W,x),sub(W,y)]){let s=sign(sub(z,e));if(s<0)throw Error("wall "+mode+" "+i);if(!s)touch++;}
  for(let j=0;j<i;j++){
   const [u,v,c,s]=p[j],dx=sub(x,u),dy=sub(y,v);
   const gs=[[a,b,c,s], [neg(b),a,c,s],[c,s,a,b],[neg(s),c,a,b]].map(([X,Y,C,S])=>sign(sub(ab(dot(dx,dy,X,Y)),half(add(one,add(ab(dot(X,Y,C,S)),ab(dot(X,Y,neg(S),C))))))));
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i},${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 }
 if(p.length!==54)throw Error("count");
 out.push({mode,count:p.length,pairs,tangent,touch,width:["6.5+sqrt(2)","6+8/(3*sqrt(2))","6.496+sqrt(2)"][mode]});
 }
 return out;
}
console.log(JSON.stringify(exactFull54(),null,2));
