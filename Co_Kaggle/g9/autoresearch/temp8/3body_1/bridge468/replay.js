const fs=require('node:fs');
function run(csv){
const L=new Map(csv.trim().split(/\r?\n/).slice(1).map(l=>l.split(",").map(Number)));
if(L.size!==1000||L.get(468)!==22)throw Error("unexpected input");
const scored=new Map();let w=21.982,root=468;
for(let b=0;b<=2;b++){
 const W=w*1.0000001;
 for(let n=1;n<=root;n++)if(W<L.get(n)&&W<(scored.get(n)?.W??Infinity))scored.set(n,{n,W,old:L.get(n),gain:(L.get(n)-W)/Math.sqrt(n)});
 root+=Math.floor(w)+Math.floor(w+1);w++;
}
function cap(ma,mb){
 const A=Array.from({length:22},()=>Array(39).fill(-Infinity));A[0][0]=0;
 for(let i=0;i<21;i++)for(let j=0;j<=38;j++)if(isFinite(A[i][j]))
 for(let a=1;a<=Math.min(ma,21-i);a++)for(let b=Math.max(a-1,1);b<=Math.min(mb,38-j);b++){
   let c=Math.floor(.982*a+(3-2*Math.SQRT2)*b);
   const v=BigInt(491*a+1500*b-500*c),t=2n*BigInt(1000*b)**2n;
   if(v<=0n||v*v<=t||(v>500n&&(v-500n)**2n>=t))throw Error("irrational floor");
   A[i+a][j+b]=Math.max(A[i+a][j+b],A[i][j]+c);
 }
 return A[21][38];
}
const counts=[...scored.values()].sort((a,b)=>a.n-b.n),sum=counts.reduce((s,x)=>s+x.gain,0);
const dp={all:cap(21,38),maxLines7:cap(7,38),maxTiles11:cap(21,11)};
return {counts,sum,dp};
}
console.log(JSON.stringify(run(fs.readFileSync(process.argv[2]||'../inputs/s13_scalar_spans_only.csv','utf8')),null,2));
