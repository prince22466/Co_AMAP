"""Exact rational interval and subdivision upper bounds for the four prescribed topologies."""
import argparse, itertools as it, json, math
from fractions import Fraction as F
from pathlib import Path
from .design import L,k,h,phi,cmin,cmax,rl,rhi,hw,prod,cs,ss,shallowX,shallowY,angle
LINES=[phi+h*j for j in range(k)]
DODGE=F(1,10**18) # Not needed for Fraction arithmetic; makes every interior certificate strict.
def roles(tilts,dim):
    out=[]
    for z in tilts:
        a=(math.cos(z[2])+math.sin(z[2]))*.5
        near=[i for i,p in enumerate(LINES) if abs(float(p)-z[dim])<a-1e-10]
        assert near and (len(near)==1 or len(near)==2 and near[0]+1==near[1])
        out.append((z[2]!=angle,near,1 if z[dim]>=float(LINES[near[0]]) else -1))
    return out
def phase_intervals(tiles,holes,dim):
    # Input roles are selected by the tested finite topology; all resulting endpoints use Fraction.
    R=roles(tiles,dim);sh=R[-1][1];assert not R[-1][0] and all(x[0] for x in R[:-1])
    S0=shallowX if dim==0 else shallowY
    EX=8*L-60-13*cmin-S0
    assert 0<EX<1
    def prefix(q):
        # q is the leftmost count of probe lines, not its endpoint intensity.
        m=sum(x[dim]<q for x in holes)
        C=q*(L-k)+m
        known=sum(near[-1]<q for high,near,sign in R if high)
        partial=sum(near[0]<q<=near[-1] for high,near,sign in R if high)
        U=S0 if sh[-1]<q else F(0)
        return (C-cmax*known-U-EX,C-cmin*known-U,partial)
    ans=[]
    for high,near,sign in R:
        i=near[0];p=LINES[i]
        if high:
            a0,a1=rl/2,rhi/2
            if len(near)==1:
                if sign==1:q=(p+h-a1-EX/2,p+h-a0)
                else:q=(p-h+a0,p-h+a1+EX/2)
            else:
                lo,hi,b=prefix(i+1);assert b>0
                assert not (sh[0]<i+1<=sh[-1]) # high cut chosen disconnected in the x projection.
                lo=max(F(0),lo-(b-1)*cmax);hi=min(cmax,hi)
                q=(p+a0-hi/2,p+a1-lo/2)
        else:
            a0=a1=hw
            if len(near)==1:
                b=min((cs-ss)/2,h-hw)
                q=(p-b,p+b)
            else:
                lo,hi,b=prefix(i+1);assert b==0
                lo=max(F(0),lo);hi=min(shallowX,hi)
                q=(p+hw-prod*hi,p+hw-prod*lo)
        q=(max(q[0],a0),min(q[1],L-a0))
        assert q[0]<=q[1],(dim,near,q)
        ans.append(q)
    return ans
def rect_extreme(bounds,normal,maximize):
    return sum(a*box[int((a>=0)==maximize)] for a,box in zip(normal,bounds))
def forbidden(z,bounds):
    axes0=[(1,0),(0,1),(-1,0),(0,-1)]
    if z[2]==angle:
        axes1=[(cs,ss),(-ss,cs),(-cs,-ss),(ss,-cs)]
        leg=diag=(1+cs+ss)/2
    else:
        axes1=[(1,1),(-1,1),(-1,-1),(1,-1)]
        leg=(1+rl)/2;diag=1+rl/2
    faces=[(q,lim+rect_extreme(bounds,q,False)-DODGE) for N,lim in [(axes0,leg),(axes1,diag)] for q in N]
    return faces
def covers(R,invs,depth,cap):
    stack=[(R,0)];nodes=0
    while stack:
        rect,l=stack.pop()
        nodes+=1
        if nodes>cap:return False,nodes
        if any(all(rect_extreme(rect,ax,True)<L0 for ax,L0 in z) for z in invs):continue
        if l==depth:return False,nodes
        j=max(range(2),key=lambda j:rect[j][1]-rect[j][0]);x,y=rect[j];t=(x+y)/2
        a,b=list(rect),list(rect);a[j]=(x,t);b[j]=(t,y)
        stack.extend([(a,l+1),(b,l+1)])
    return True,nodes
def cert(seed,depth=16,cap=3000):
    holes=[tuple(q) for q in seed['holes']];tiles=seed['tiles']
    assert len(holes)==4 and len(tiles)==14
    x=phase_intervals(tiles,holes,0);y=phase_intervals(tiles,holes,1)
    inv=[forbidden(z,[p,q]) for p,q,z in zip(x,y,tiles)]
    # Only convex rectangle subdivision and exact rational inequalities are used, not LP or GEOS.
    certified=[];count=0
    for i,j in it.product(range(k),repeat=2):
        if (i,j) in holes:continue
        B=[(max(F(1,2),LINES[p]-h+F(1,2)),min(L-F(1,2),LINES[p]+h-F(1,2))) for p in (i,j)]
        candidates=[q for q in inv if all(rect_extreme(B,u,False)<l for u,l in q)]
        result,n=covers(B,candidates,depth,cap);count+=n
        if result:certified.append((i,j,n))
    return {'strict_rational_site_upper':74-len(certified),'blocked_nails_and_certificate_nodes':certified,'nodes_examined':count,'depth_cap':depth,'site_node_cap':cap}
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
 d=json.loads(args.input.read_text());out=[]
 # Positive coverage control: unit box lies strictly in interior face support.
 one=[([(1,0),2]),([(-1,0),1]),([(0,1),2]),([(0,-1),1])]
 box=[(F(0),F(1)),(F(0),F(1))];assert covers(box,[one],5,32)[0]
 assert not covers(box,[],5,32)[0]
 for q in d['geometry_trials']:
    if 'seed' not in q:continue
    z=cert(q['seed']);out.append({'i':q['i'],'j':q['j'],**z})
    print(out[-1],flush=True)
 args.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
