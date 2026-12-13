# n89 split-plate closure without forced chamber assignment

This strengthens the already replayed n89 split-plate control at W0=5+7d, d=1/sqrt(2). It caps 85 below W0 only with the centered 25-diamond solid, all four T3 corner banks, and all 16 crest seats whose centers are within their original unit cells. Crest bearings are independent and arbitrary. Additional squares are no longer required to remain in a single corner chamber.

In each corner, the T3 banks or walls give the two lower-strip obstructions around each crest unit cell. For an arbitrary local crest center (a,b), both coordinates are at least .5. To see the less direct case, use footprint axes (c,s),(-s,c), c>=s; bottom vertex gives b>=(c+s)/2=z. If the left vertex projects past its lower strip, its sloped edge at local y=1 gives a>=z-s(c-s)/(2c)=1/(2c)>=.5. The same inequalities imply (1,1) lies in the crest. The previously checked incircle continuation and T3 tips then give q=x+y>=4.7 for every extra's center in nearest-corner coordinates. For the only nontrivial floor-sum-four case with fractions r,s<.5 and r+s=T<.7, the T3 tip gives r²+s²>=.25. For r>=s, the nearby crest distance squared is at most (1-r)^2+(s+.5)^2 <=1.5-T/2-1.5 sqrt(.5-T²)<1. If either fraction is >=.5, the adjacent crest is immediately within distance sqrt(.5²+.7²)<1.

Assign each extra by its center's nearest corner, reflecting as necessary to x>=y and restoring signed v=x-y when counting. Let m=W/2, R=5d, H=W-R, q=x+y, L=q-5, a=m-y, t=m-x. Let c>=s be the larger and smaller absolute axis components of the extra, g=c+s and u=c-s. Against the 5x5 solid, actual separating axes imply a+t>=R+c or ca+st>=Rc+.5. Consequently q<=H-c or q<=H-[1+u(R-v)]/g. Hence L<d if v<=R, and L<2d-.5 globally.

## Three inner slots

For |v|<=3 the q=5 section includes v±.53 strictly:
- If L<=0 or the first SAT branch holds, in orthonormal coordinates Y=dL its distance is <1-z with support z=dc; the previous 3/8 chord half-width proof applies.
- Otherwise gL+.53u<1 by dg<=1 and R-3>.535. Also uL+.53g<.75+du-.565u²<1, by g=sqrt(2-u²) and L<d-(R-3)u/g. These are precisely the two unsigned native axis projection tests for the endpoints.

The four blocked tips v=±1,±3 constrain each inner center to one of three slots of v-span <=.94. Any two centers in one slot would have separation squared <=(.94²+(d+.3)²)/2<1. Hence three.

## Two outer slots

For v>3, x>4 or else the adjacent crest center is within sqrt(.5). If y>=1.25, v>R would violate the global q bound. With 3<v<=R, q<=W-6d, v<=W-6d-2.5. Because the crest tip (4,1) cannot lie inside the extra, cL>=.5+u(y-1). The first SAT branch yields cL<c(2d-c)<=.5, contradiction. The second yields cL<2dc-.5-ut; combining with the tip gives u(t+y-1)<2dc-1<=du. However t+y-1=m-1-v>2.5d-1>d. Thus y<1.25. If y<=1, incircle separation from the crest gives x>=3.5+sqrt(3)/2. Else the point (4,1) versus the extra incircle gives x>4+sqrt(3)/4. Hence x-span<.61, y-span<.75 and diameter<1, so at most one. Reflect v<−3 for the other outer slot.

Total at most 5 per nearest-center quadrant, i.e. 25+24+16+20=85. If any crest leaves its original center cell, or the centered solid changes, these arguments do not apply. This is not a global n89 result or an earned score improvement.
