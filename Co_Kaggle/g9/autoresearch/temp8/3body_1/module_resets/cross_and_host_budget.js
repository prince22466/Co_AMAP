/*
Source-free n150 cross with four caps and n55 host-cap comparison.

n145 exact at W=9*sqrt(2): integer diamond sites |U|+|V|<=8 except
the four outer axial points; replace these with four world-upright corner
flush caps. 141 rotated plus four upright. The two axes and caps contribute
29 seats, and four triangular wedges 28 each. Full paid count, not n150.

A leg-L right-isosceles triangle fits at most 29 arbitrary-bearing unit
squares for L<=8.0085. Apply pitch t=.974, 8 vertical sections and 5
parallel to the hypotenuse. Summed capacities (8+5*sqrt(2))*L-66*t.
For a unit square projected span w in either direction, at most two
positive lines touch its interior. Their total chord >=min(1/c,F(w²-1)),
F(u)=2/(1+sqrt(1+u))+2*(1-t)/u, c the near-parallel cosine. If one
direction uses plateau its cost ≥1 and the other >=F(1); otherwise Jensen
with u1=|sin 2θ|,u2=|cos 2θ| gives ≥2F(1/sqrt(2))>=1+F(1).
For 30 units payment exceeds capacity by .00016717 already at L=8.0085.
Tilted axial directions u=0 are handled by a full chord. Lines coincident
with a boundary can be approached generically (half-open intervals).
For the physically unchanged axis trains and corner-flush caps, no
arbitrary square straddles the central thin channel at W=9*sqrt(2).
At the enlarged guarded width W<=12.73958502 a straddler can overhang the
wedge boundaries by <.000071 each, leaving an enclosing triangle
L<8.00841. This scope caps at 33 held (29D+4U) plus 4*29 new, i.e. 149 total. No unrestricted n150 impossibility or gain.

n55 scope: k^2 saturated upright hosts, h=W-k, d<=h<2sqrt(2)/3.
Full markers force all extras inside h×h interior gaps; each enter all
four borders with positive chords (otherwise opposite border chord
>h). Each contacts four ordered host corners. With c>=s>0, R=h(c+s)-1,
two opposite-face pairs each cost <=R in (c,s)-weighted deviations,
implying total <=2R/s<=2(h-sqrt(1-h²)) per extra. The two normal deviations
on any one face sum <h; two extras cannot share a gap row or column, by
monotonic hosts. In the 2m row incidences at least 2m-k shared ranks
charge at least h to facing deviations, similarly in columns; disjoint
accounting yields (4m-2k)h <=2m(h-sqrt(1-h²)). Thus m<=kh/(h+sqrt(1-h²)).
At h=.925 and k=7 this caps 4 beyond 49U, not six. Even h just below
2sqrt(2)/3 allows at most 5. At threshold the 8-unit rectangular witness
below has a precisely vanishing chord, not grounds for extending the
bound. Any improvement beyond S13 of this saturated inventory would
be under .0004 direct. Only these material counts; no unrestricted n55.
*/
function exactN150Cross(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[0,864],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 function uv(U,V,t){p.push([add(hf(S),mulD(sub(U,V))),add(hf(S),mulD(add(U,V))),t]);}
 for(let i=-8;i<=8;i++)for(let j=-8;j<=8;j++)if(Math.abs(i)+Math.abs(j)<=8&&!(Math.abs(i)===8||Math.abs(j)===8))uv([96*i,0],[96*j,0],1);
 for(let z of [-1,1]){const a=[864*z,-48*z];uv(a,[0,0],0);uv([0,0],a,0);}
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0];
  for(let d of [x,y,sub(S,x),sub(S,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN150Cross(),null,2));

function exactN55Domino(){
 const add=([a,b],[c,d])=>[a+c,b+d],neg=([a,b])=>[-a,-b],sub=(a,b)=>add(a,neg(b)),hf=([a,b])=>[a/2,b/2],mulD=([a,b])=>[b,a/2],m=([a,b],k)=>[a*k,b*k];
 function sg([a,b]){if(!a)return Math.sign(b);if(!b||a*b>0)return Math.sign(a);return (a*a>2*b*b)?Math.sign(a):Math.sign(b);}
 const abs=x=>sg(x)<0?neg(x):x,S=[192,64],H=[288,64],out=[];
 for(let mode=0;mode<1;mode++){
 const p=[];
 for(let x of [[48,0],[144,64]])for(let y of [[48,0],[144,32],[240,64]])p.push([x,y,0]);
 p.push([[96,32],[96,16],1],[[96,32],[192,48],1]);
 let pairs=0,touch=0,tangent=0,walls=0;
 for(let i=0;i<p.length;i++){
  const [x,y,t]=p[i],e=t?[0,48]:[48,0];
  for(let d of [x,y,sub(S,x),sub(H,y)]){let sign=sg(sub(d,e));if(sign<0)throw Error(`wall ${mode} ${i}`);if(!sign)touch++;walls++;}
  for(let j=0;j<i;j++){
   const [u,v,f]=p[j],dx=sub(x,u),dy=sub(y,v);
   const v1=t!==f?[48,48]:[96,0],v2=t!==f?[96,48]:[0,96];
   const gs=[...(t===0||f===0?[sub(abs(dx),v1),sub(abs(dy),v1)]:[]),...(t||f?[sub(abs(add(dx,dy)),v2),sub(abs(sub(dx,dy)),v2)]:[])].map(sg);
   if(gs.every(x=>x<0))throw Error(`collision ${mode} ${i} ${j}`);if(gs.every(x=>x<=0))tangent++;pairs++;
  }
 } out.push({mode,n:p.length,pairs,walls,tangent,touch});}
 return out;
}
console.log(JSON.stringify(exactN55Domino(),null,2));
