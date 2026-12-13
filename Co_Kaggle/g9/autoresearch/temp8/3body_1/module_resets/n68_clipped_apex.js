/*
Source-free n68 control and occupied-rank scope at W=8.743.

Exact 67: bottom T4/T4, top T3/T3 (32 uprights), 6x6 diamond grain
center (W/2,(W+1)/2), delete only the top apex. 2,211 pairs/268 walls.
The target true68 would improve S13 by .006766 guarded. This did not occur.

The related fixed four-bank material with any 35 diamonds plus one
arbitrary square cannot make 68 at this width. Rotate coordinates
u=d(x+y-W-.5),v=d(y-x-.5), d=1/sqrt(2). From Tq toes inward x+y≥q+2r,
where r=d for the axis/diagonal contact of fixed 45-degree units,
r=.5 for the incircle test on an arbitrary. This is obtained by the
bottom edge and at least one of the two neighboring risers of the stair:
if x=i+e,y=q-i+f and e+f<2r, then f>=r and e<r so the preceding step
intersects the body; at the edge use the last tooth and the wall.
Then |u|,|v|<=a=d(W-3.5-2d) for D, <=b=d(W-4.5) for arbitrary X.
D wall implies u+v<=U=d(W-1-2d). Floor bins (u+a,v+a) fill all 6×6
except (5,5), which violates the wall. Ten complete ranks pin the
interior cells close to i-2.5 by the chain of 1-spacings.

If u,v<=2 for X, nearest occupied interior bin is within .708 both
coordinates, violating its incircle distance to D (sqrt(2)*.208<.5).
Otherwise reflect so v>=u and v>2. A top 5-unit rank has v_i∈[5-a,a],
and any |v-v_i|<.708, so X must be >.9546 away in u to each.
Inside it would need at least 3+2*.9546 span, vs available U-5+2a<4.890.
At right endpoint u,v>2.247 and <=2.522, so the top and right ranks
have transverse offset <.5. Own SAT then needs a longitudinal difference
>=.5+.5/c, c the larger absolute orientation component. Both directions
need u,v>=5-a+.5(1/c-1), while wall u+v<=U+1-c; no solution by c+1/c>=2.
Left endpoint forces u<-2.772 and x<.998, then first wall tooth gives
y>=4.5, v>2.2467, and x>=.5 gives v<2.704. Hence |v-v_i|<.5 and again
>=.5+.5/c separation. Account for the first T4 tooth with x+y>=4+2dc
(using its bottom vertex or the chord on x=1 if that vertex protrudes).
Thus u>=-a-(1-c); maximum width credit over pure D <=1.5-c-.5/c<=.085787
is less than the .11015 missing between top rank and its left endpoint.
These statements do not bind non-45-degree retyping of multiple D,
moving the bank roles, or placing 68 with a different material mix.
*/
function exactN68Precursor(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[17486,0],O=hf(S),d=[0,1000],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let ex of [0,1])for(let ey of [0,1]){let n=ey?3:4;
 for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
   let x=[i*2000+1000,0],y=[j*2000+1000,0];if(ex)x=sub(S,x);if(ey)y=sub(S,y);p.push([x,y,0]);
 }}
 for(let i=-2.5;i<=2.5;i++)for(let j=-2.5;j<=2.5;j++)if(i!==2.5||j!==2.5)p.push([add(O,m(d,i-j)),add(add(O,[1000,0]),m(d,i+j)),1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,1000]:[1000,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[1000,1000]:[2000,0],v2=t!==f?[2000,1000]:[0,2000];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN68Precursor(),null,2));
