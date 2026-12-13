/*
Continuous phase and bearing upper bounds for the integer-cut chord credit
of a touching k-by-k solid module. No source poses. For world orientation
(c,s), c>=s>=0, positive chord at perpendicular coordinate X is
min(k/c,(P-|X|)/(cs)), P=k(c+s)/2. Sum over integer translates is periodic
piecewise linear, so a phase minimum occurs at P or R=k(c-s)/2 up to
reflection. Code bounds both by outward fixed-point integer intervals as
t=tan(theta/2) ranges 0..tan(pi/8); remaining small-t interval uses the
conservative k^2*2t/(2+2t) sum of optimistic single-tile credits.

Independent replay: 70,843/76,843/78,843 intervals, bounds on one-axis
savings .532767222046/.518618685475/.511918409019 for k=3/4/5. These can be
used optimistically per block; they do not imply their phases coexist.
Historical n468 at W21.982 needs 6.378 per-axis credit, yielding >=44/51/60
total tilted tiles if it has one such solid block (optimistically priced
other tilts at 3-2*sqrt(2) each). This is a material screen, not global cap
or a reopened scope.

At the exact common bearing c=(4+sqrt(2))/6, s=(4-sqrt(2))/6, center-vacancy
ring of 8 units is legal in its own tiling. At one integer phase on both
axes, solid 3x3 produces chord sum 3/c+36/7; center alone has 1/c.
Then ring credit is 8-2/c-36/7 = .640754482, greater than the full
block's .532560294 at the same phase. Externally the ring still owes one
replacement tile; this is not a full-box offer or a claim of optimality.
*/
function solidCert(k=3,lo=60000,step=5){
const D=1000000000000n,O=D;
const up=(n,d)=>(n+d-1n)/d,min=(a,b)=>a<b?a:b,max=(a,b)=>a>b?a:b,abs=x=>x<0n?-x:x;
function cs(n){let m=1000000n,j=BigInt(n),z=m*m+j*j;return [ (m*m-j*j)*D/z,up((m*m-j*j)*D,z),2n*m*j*D/z,up(2n*m*j*D,z) ];} 
let worst=-D,at=null,N=0;let kk=BigInt(k);
for(let t=lo;t<414214;t+=step){let [_,cU,sL]=cs(t),[cL,,,sU]=cs(Math.min(414214,t+step));
let PL=kk*(cL+sL)/2n,PU=up(kk*(cU+sU),2n),RL=kk*(cL-sU)/2n-1n,RU=up(kk*(cU-sL),2n),hL=kk*D*D/max(cU,sU),denU=up(cU*sU,D),gates=[];
for(let [xL,xU] of [[PL,PU],[RL,RU]]){
 let lines=0n;for(let i=-2*k-1;i<=2*k+1;i++){let p=BigInt(i)*D;
   let cap=PL-max(abs(xL+p),abs(xU+p));
   if(cap>0n) lines+=min(hL,cap*D/denU);
 }gates.push(lines);
}
let upper=kk*kk*D-min(...gates);if(upper>worst){worst=upper;at=t;}N++;
}
const lowAngle=Math.pow(k,2)*(2*lo/1e6)/(2+2*lo/1e6);
return {k,lo,step,N,gridUpper:Number(worst)/1e12,at,lowAngle};
}
console.log(solidCert(3,60000,5)); // 70843 bins; .532767222046
console.log(solidCert(4,30000,5)); // 76843 bins; .518618685475
console.log(solidCert(5,20000,5)); // 78843 bins; .511918409019
