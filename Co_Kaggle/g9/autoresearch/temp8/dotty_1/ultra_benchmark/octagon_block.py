"""Minimum equal-area nominal length for a *rigid* 2-by-2 block.

For |x|,|y|<=h and |x|+|y|<=(2-t)h, area=L^2, h=L/sqrt(4-2t^2).
A translated rigid square of side 2 fits iff one centered at the origin
does, because width is unchanged by translation and the container is
centrally symmetric. Restrict its angle to [0,pi/4] by D4 symmetry.
The x/y support = cos(theta)+sin(theta) rises; the diagonal support
requirement h >= 2*cos(theta)/(2-t) falls. Equate them. This is not a
bound on four independently repositioned tiles.
"""
import argparse,json,math
import numpy as np

def minimum_block_side(t):
    if not 0 <= t <= 1:
        raise ValueError('clipping fraction must be in [0, 1]')
    return 2*math.sqrt((4-2*t*t)/((2-t)**2+t*t))

def independent():
    a=np.linspace(0,math.pi/4,32769)
    c=np.cos(a);s=np.sin(a)
    cx=np.array([-1.,-1.,1.,1.])[:,None]
    cy=np.array([-1.,1.,-1.,1.])[:,None]
    x=c*cx-s*cy;y=s*cx+c*cy
    axial=np.maximum(np.max(abs(x),axis=0),np.max(abs(y),axis=0))
    diagonal=np.max(abs(x)+abs(y),axis=0)
    ts=np.linspace(0,1,201)
    res=[math.sqrt(4-2*t*t)*float(np.min(np.maximum(axial,diagonal/(2-t))))-minimum_block_side(t)
         for t in ts]
    assert min(res)>-1e-12 and max(res)<5e-5,res
    peak=2-math.sqrt(2)
    assert abs(minimum_block_side(peak)-2**1.25)<1e-14
    return dict(angle_samples=len(a),clipping_values=len(ts),grid_minus_formula_max=max(res),
                maximum=[peak,minimum_block_side(peak)])

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--stage',nargs=2,type=float,action='append',default=[],metavar=('T','L'))
    args=a.parse_args()
    checks=independent()
    checks['stages']=[dict(clipping=t,L=L,rigid_min=minimum_block_side(t),
                           rigid_block_excluded=L<minimum_block_side(t)-1e-12)
                      for t,L in args.stage]
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
