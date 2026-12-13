/*
Conditional n570 W=23.985, no pose input or assignment to fit.
D=570−23W=18.345, c*=3−2sqrt(2): at least107 nonuprights.
If exactly107, available angular loss 107*c*−D=.013297652...
over the axes separately. For folded angle val theta, maximum individual
credit = (p−1)/(p+1), p=cos(theta)+sin(theta). One theta<=31.66 loses
.0133041, eight theta<=40 lose .0148061. Hence all 107 >31.66 deg
and at least 100 >40 deg. Not true of 108: its angle budget alone could
admit three with folded angle <=20.

For each generic phase in (.985,1) and either axis, vertices are 23
unit-spaced cuts; a tilt spans at most adjacent probes and can bridge
them to form a connected run. A run with a active cuts and b tilts
has integer extra capacity floor(.985*a+b*c*). With 107 tilts even
one inactive cut prevents meeting all 41 extras. Total live real
capacity is 41+.013297652, so whole-run rounding losses must fit
that combined margin. Exact integer Q(sqrt(2)) claims use analytic
sign checks after computing every floor. The 2,230 pair tests leave
29 types, 14 unordered accounting signatures, <=3 runs, one of size
>=12 and one with >=41 tilts (not necessarily same run). These are
necessary only; no estimate that all cuts in both axes can coexist.

Optional independent relaxed DP: at 23.985 and 108 tilts, and also at
22.985 n523 with 102 tilts, minima of largest line span and largest
tilt population drop to 3 and 12 (separate minimizations); no minimum
107 signature extrapolation. This is a material screen for a prospective
physical full-count design, no blind fit or official score.
*/
function exactSignatures(m=23,T=107,h=985,D=41){
 const sign=(a,b)=>a===0n?(b===0n?0:b>0n?1:-1):b===0n||a*b>0n?(a>0n?1:-1):(a*a>2n*b*b)===(a>0n)?1:-1;
 const H=BigInt(h),K=1000n,opts=[];
 for(let a=1;a<=m;a++)for(let b=Math.max(a-1,1);b<=T;b++){
 let C=Math.floor(h*a/1000+(3-2*Math.SQRT2)*b+1e-10);
 let U=H*BigInt(a)+K*BigInt(3*b-C),V=-2n*K*BigInt(b);
 if(sign(U,V)<0||sign(U-K,V)>=0)throw Error("floor");
 let U0=H*BigInt(m)+K*BigInt(3*T-D),V0=-2n*K*BigInt(T);
 if(sign(U-U0,V-V0)<=0)opts.push([a,b,C]);
 }
 let signatures=[];
 function pick(i,a,b,c,p){if(!a){if(!b&&!c)signatures.push(p);return;}
 for(let j=i;j<opts.length;j++){let v=opts[j];if(v[0]<=a&&v[1]<=b&&v[2]<=c)pick(j,a-v[0],b-v[1],c-v[2],[...p,v]);}}
 pick(0,m,T,D,[]);
 return {typeCount:opts.length,checkedPairs:Array.from({length:m},(_,i)=>T+1-Math.max(i,1)).reduce((a,b)=>a+b,0),signatures};
}
console.log(exactSignatures()); // 2230 pairs, 29 types, 14 signatures

function mins(m,T,h,D){
let f=[];for(let a=1;a<=m;a++)for(let b=Math.max(1,a-1);b<=T;b++)f.push([a,b,Math.floor(h*a+(3-2*Math.SQRT2)*b+1e-10)]);
function cap(al,bl){let dp=Array.from({length:m+1},()=>Array(T+1).fill(-1e9));dp[0][0]=0;
 for(let a=1;a<=m;a++)for(let b=1;b<=T;b++)for(let [x,y,z] of f){if(x<=a&&x<=al&&y<=b&&y<=bl){let q=dp[a-x][b-y]+z;if(q>dp[a][b])dp[a][b]=q;}}
 return dp[m][T];
}
function first(n,fn){let a=1,b=n;while(a<b){let q=(a+b)>>1;if(fn(q)>=D)b=q;else a=q+1;}return a;}
return {minLines:first(m,x=>cap(x,T)),minTilts:first(T,x=>cap(m,x))};
}
console.log(mins(23,108,.985,41),mins(22,102,.985,39));
