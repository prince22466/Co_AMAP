function check(){
const n=10,id=(x,y)=>10*y+x,inx=x=>x>=0&&x<10;
let N=0,K=0,K1=0,K2=0,nodes=0,worst=0,sample=[],events={},early;
const p=new Int32Array(10),q=new Int32Array(10);
function one(){
 N++;
 for(let i=0;i<10;i++)q[p[i]]=i;
 let E=[],empty=false;
 for(let y=0;y<9;y++){
 let yA=p[y+1]>p[y]?y+1:y,yB=2*y+1-yA;
 for(let x=p[yB];x<p[yA];x++)if((q[x]-yA)*(yB-yA)>=1&&(q[x+1]-yB)*(yA-yB)>=1){
 let A=id(x,yA),B=id(x+1,yB),opts=[];
 for(let [a,b] of [[A,B],[B,A]]){
 let ex=b%10-a%10,ey=(b/10|0)-(a/10|0);
 for(let [e,f] of [[ex,-10*ey],[10*ey,-ex]]){
 function hole(z,d){let x=z%10,y=z/10|0;return Math.abs(d)==1?(p[y]-x)/d:(q[x]-y)*10/d}
 if((Math.abs(e)==1&&!inx(a%10-e))||(Math.abs(e)==10&&!inx((a/10|0)-e/10)))continue;
 let l=a-e,j=l-f,rise=hole(l,f);
 if(rise<=0)continue;
 let ht=hole(a,e),vt=hole(a,-f);
 if(ht<=0||vt<=0)throw Error('not double critical');
 let xMove=[a],yMove=[a];
 for(let k=1;k<ht;k++)xMove.push(a+k*e);
 for(let k=1;k<vt;k++)yMove.push(a-k*f);
 for(let k=0;k<rise;k++)yMove.push(l+k*f);
 opts.push({a,b,e,f,l,j,move:xMove.concat(yMove.slice(1)),hold:[b,j],xMove,yMove});
 }
 }
 E.push(opts);
 if(!opts.length)empty=true;
 }
 }
 if(!E.length)throw Error('no crossings');
 events[E.length]=(events[E.length]||0)+1;
 if((''+Array.from(p)=='1,3,5,7,9,0,2,4,6,8'))early={counts:E.map(os=>os.length),opts:E};
 if(empty)return;
 K++;
 E.sort((a,b)=>a.length-b.length);
 let before=nodes,pick=[];
 function rec(i,level){
 nodes++;
 if(nodes>4000000)throw Error('node budget');
 if(i>=E.length)return true;
 loop:for(let o of E[i]){
 for(let r of pick){
 if(r.move.includes(o.b)||o.move.includes(r.b)||r.move.includes(o.a)||o.move.includes(r.a))continue loop;
 if(level==2&&(r.move.includes(o.j)||o.move.includes(r.j)))continue loop;
 }
 pick.push(o);
 if(rec(i+1,level))return true;
 pick.pop();
 }
 return false;
 }
 if(!rec(0,1))return;
 K1++;pick=[];
 if(!rec(0,2))return;
 K2++;
 if(sample.length<5)sample.push({p:Array.from(p),opts:pick});
 worst=Math.max(worst,nodes-before);
}
function gen(i,used){
 if(i==5){one();return}
 for(let k=0;k<10;k++){
 let bit=1<<Math.min(k,9-k);
 if(used&bit)continue;
 p[i]=k;p[9-i]=9-k;
 gen(i+1,used|bit);
 }
}
gen(0,0);
return {N,K,K1,K2,nodes,worst,sample,events,early};
}
console.log(JSON.stringify(check()));
