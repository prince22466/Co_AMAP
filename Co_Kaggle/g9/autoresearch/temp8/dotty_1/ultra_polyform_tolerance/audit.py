"""Independently replay rational geometry/branch lower bounds and physical CSV pairs."""
from fractions import Fraction as F
import argparse,hashlib,itertools,json,math
from pathlib import Path
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_polyform.transfer import stencil,correspondence
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20
from ..ultra_58_crop.crop import BASE
X=(F(1),F(0));Y=(F(0),F(1));H=F(1,2);G=F(1,10000000)
def t(a):return (-a[1],a[0])
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def pt(p):return tuple(map(F,p))
def tiles(S):return [(pt(c),pt(u)) for c,u in S]
def supp(a,u):return (abs(dot(a,u))+abs(dot(a,t(u))))/2
def sep(a,b):
    C,u=a;D,v=b
    return max(abs(dot(n,sub(C,D)))-supp(n,u)-supp(n,v) for n in (u,v,t(u),t(v)))
def domain(S):
    lo=tuple(min(p[i]-supp(e,u) for p,u in S) for i,e in enumerate((X,Y)))
    hi=tuple(max(p[i]+supp(e,u) for p,u in S) for i,e in enumerate((X,Y)))
    return lo,hi
def free(S,x_bounds,y):
    # Direct signed support intersection, not the receipt's polygon
    # edge-intersection implementation.
    R=[]
    for p,u in S:
        lo=-F(100);hi=F(100)
        for a,b in (u,t(u)):
            v=dot(p,(a,b))-b*y
            if a==0:
                if abs(v)>=H:lo=1;hi=0;break
            else:
                x,z=sorted(((v-H)/a,(v+H)/a))
                lo=max(lo,x);hi=min(hi,z)
        if lo<hi:R.append((lo,hi))
    x0,x1=x_bounds;p=x0;U=[]
    for q,r in sorted(R)+[(x1,x1)]:
        if q>p:U.append((p,q))
        p=max(p,r)
    return U
def all_routes(p,d):
    a=v20_audit(d/p['file'],p['bound'])
    assert a['side']==p['side'] and json.loads(json.dumps(a['routes']))==p['routes']

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('d',type=Path);o=q.parse_args();d=o.d
    b=d/'receipt.json';R=json.loads(b.read_text());rob=F(R['max_center_budget'])
    n=0;m=0;cuts=0;pos=[];neg=[]
    for h,v in (('submission_13.csv',BASE),('autoresearch/common/official_v20.ipynb',V20)):
        assert hashlib.sha256(Path(h).read_bytes()).hexdigest()==v
    for z in R['rows']:
        if 'old' not in z:continue
        n+=1;P=tiles(z['old']);O=P[:25];N=list(map(pt,z['nom']))
        assert all(dot(u,u)==1 for c,u in P)
        assert min(sep(a,b) for a,b in itertools.combinations(P,2))==F(z['old_min_sat'])
        A,B=domain(P);L=max(y-x for x,y in zip(A,B));W=z['old_inlet_certificate']
        S0=tuple(y-L for y in B);S1=tuple(x+L for x in A)
        assert [S0,S1]==list(map(pt,W['envelope'])) and F(W['same_width'])==L
        D=F(W['chord_radius']);before=S0[1]+H;end=S1[1]-H
        for y,g in map(pt,W['slices']):
            intervals=free(P,(S0[0],S1[0]),y)
            assert max((b-a for a,b in intervals),default=F(0))==g
            assert g*g+4*D*D<1 and y-D<=before<=y+D
            before=y+D;cuts+=1
        assert before>=end and W['complete']
        post,L4,U5,L5,V5,ring=stencil(F(z['params'][0]))
        anchor=lambda w:(F(30001,10000)+w[0]-2,F(30001,10000)+w[1]-2)
        assert F(z['old_center_deviation'])==max(abs(x) for (a,u),c in zip(P[25:],L4+U5) for x in sub(a,anchor(c)))
        assert F(z['held_post_center_deviation'])==max(abs(x) for (a,u),c in zip(P[:5],post) for x in sub(a,anchor(c)))
        assert correspondence([(float(x),float(y),math.atan2(float(u[1]),float(u[0]))) for (x,y),u in P],
            origin=(1.0001,1.0001),alpha=F(z['params'][0]),pose_tolerance=1.e-7) is None
        M=z['recut']
        if M['status']=='physical_candidate':
            m+=1;Q=tiles(z['new']);assert len(Q)==len(P)+1 and Q[:25]==O and domain(Q)==(A,B)
            assert min(sep(a,b) for a,b in itertools.combinations(Q,2))==F(z['new_min_sat'])
            actual=max(abs(x) for (a,u),c in zip(Q[25:],N) for x in sub(a,c))
            assert actual==F(M['needed'])<=rob and z['meets_all_gates']
            for axis,AA,BB,edges in zip(range(2),M['lower'],M['upper'],M['edges']):
                xmin,xmax=map(pt,(AA,BB));C=[a[axis] for a,u in Q[25:]]
                assert all(x<=s<=y for x,s,y in zip(xmin,C,xmax))
                assert all(C[j]-C[i]>=1+G for i,j in edges)
                ep=M['requiring'][axis];rk=F(M['axis_radii'][axis])
                if ep:
                    ty,chain,_,_=ep;i=chain[0];j=chain[-1]
                    assert all([a,b] in edges for a,b in zip(chain,chain[1:]))
                    dist=(len(chain)-1)*(1+G)
                    f=[N[i][axis]+dist-xmax[j],xmin[i]+dist-N[j][axis],(N[i][axis]+dist-N[j][axis])/2][ty]
                    assert rk==f
            assert actual==max(map(F,M['axis_radii']))
            pos.append((z['index'],float(actual),float(z['max_held_angle_deg'])))
        else:
            G2=z['bearing_free_row_gate'];u,v=pt(G2['common_gap']);y=F(G2['strike'])
            assert G2['proved'] and (u,v) in free(O,(A[0],B[0]),y)
            assert G2['indices']==[i for i,(x,h) in enumerate(N) if h==y]
            assert all(u<=N[j][0]-rob and N[j][0]+rob<=v for j in G2['indices'])
            threshold=F(G2['minimum_four_chord_width'])/4
            assert v-u<4*threshold and threshold*threshold+(2*rob)**2<1
            neg.append((z['index'],float(v-u),float(threshold*4)))
    for r in R['physical']:
        u=r['unchanged'];v=r['recut'];all_routes(u,d);all_routes(v,d)
        old=list(groups(d/u['file']))[0][1];new=list(groups(d/v['file']))[0][1]
        assert len(new)==len(old)+1 and list(old)[:25]==list(new)[:25] and u['side']==v['side']
    z=dict(primary_sha=hashlib.sha256(b.read_bytes()).hexdigest(),valid_predecessors=n,
           independently_replayed_old_chords=cuts,physical_replacements=m,
           cases=pos,negative_bearing_free=neg,
           physical_sides=[(r['index'],r['unchanged']['side'],r['recut']['side']) for r in R['physical']],
           unchanged_protected_rows_per_pair=25)
    (d/'audit.json').write_text(json.dumps(z,indent=2)+'\n');print(z,flush=True)
if __name__=='__main__':main()

