"""Directed interval checks of raw n91 shape-support diagnostics."""
import argparse,csv,hashlib,io,itertools,json,math
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.score_official import verify
mp.mp.dps=66
I=mp.iv;I.dps=52
def J(x):return I.mpf(str(x))
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def sub(a,b):return [u-v for u,v in zip(a,b)]
def vec(a):return [I.cos(a),I.sin(a)]
def perp(u):return [-u[1],u[0]]
def q(a):return abs(I.cos(a))+abs(I.sin(a))
def mxd(x):return max(map(hi,x))
def mnd(x):return min(map(lo,x))
def out(x,p=24):return mp.nstr(x,p)
def printed(a,x,t='2e-8'):
    y=mp.mpf(str(a));assert lo(x)-mp.mpf(t)<=y<=hi(x)+mp.mpf(t),(a,x)
def read(s):return [tuple(x[k] for k in ('x','y','angle')) for x in csv.DictReader(io.StringIO(s))]

def input_check(src):
    z=src.read_text();raw=read(z);assert len(raw)==91
    routes={'decimal':raw,'python_float_repr':[tuple(repr(float(u)) for u in v) for v in raw]}
    for k,m in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        routes[k]=read(pd.read_csv(io.StringIO(z),float_precision=m).to_csv(index=False))
    O={}
    for k,v in routes.items():
        n,c,s,t=verify((91,v));assert n==91 and s and F(s)<F('10.00000401')
        O[k]=s
    return O,[list(map(J,x)) for x in raw]
from decimal import Decimal as F

def bwidth(p,r,t):
    a=abs(p[2])+t
    return (J('.5')-r)*I.cos(a)-J('.5')*I.sin(a)
def plt(P,g,r,m,t):
    B={i:bwidth(P[i],r,t) for i in g}
    assert min(lo(x) for x in B.values())>0
    return min(lo(B[i]+B[j]-abs(P[i][0]-P[j][0])-2*m) for i,j in itertools.combinations(g,2))
def disk_pitch(P,g,m):
    D=[abs(P[j][0]-P[i][0])+2*m for i,j in zip(g[:-1],g[1:])]
    assert mxd(D)<1
    return 1+sum(I.sqrt(1-z*z) for z in D)
def pitch(P,g,r,m):
    D=[abs(P[j][0]-P[i][0])+2*m for i,j in zip(g[:-1],g[1:])]
    Q=[q(P[i][2]) for i in g];R=2*r
    S=(1-R)*(Q[0]+Q[-1])/2+R
    for z,u,v in zip(D,Q[:-1],Q[1:]):
        a=(1-R)*(1/u+1/v)/2; b=z-a
        ud=I.sqrt(1-z*z)
        if hi(b)<=0:p=a+R
        elif lo(b)>0 and hi(b)<=lo(R):p=a+I.sqrt(R*R-b*b)
        else:p=J(0)
        # One of the two lower enclosures is valid irrespective of
        # which branch of the true rounded supporting set is active.
        S+=ud if lo(ud)>=lo(p) else p
    return S

def face(P,z):
    i,j,k,rr,s=[z[x] for x in ['i','j','owner','q','sgn']]
    v=i+j-k;n=[a*s for a in vec(P[k][2]+rr*I.pi/2)];t=perp(n);d=sub(P[j],P[i])[:2]
    h=(1+q(P[i][2]-P[j][2]))/2
    gap=dot(n,d)-h;assert lo(gap)>0
    X=vec(P[v][2]);Y=perp(X);proj=[dot(n,u) for u in (X,Y)]
    assert all(lo(x)>0 or hi(x)<0 for x in proj)
    g=sum((1 if lo(p)>0 else -1)*dot(t,u) for p,u in zip(proj,[X,Y]))/2
    l=g-J('.5');r=g+J('.5');b=dot(t,d)
    assert lo(b)>hi(l) and hi(b)<lo(r)
    assert lo(l)<0 and hi(r)>0 and (lo(b)>0 or hi(b)<0)
    # The orthogonal projection remains in that scaled Minkowski core
    # edge until the corresponding endpoint equals the fixed tangent b.
    z0=(1-(b/r if lo(b)>0 else b/l))/2
    printed(z['exit_radius'],z0,'3e-15')
    return out(lo(z0)),out(hi(z0))

def incident_audit(P,G,R):
    A=set.union(*(set(g) for g in G));V={tuple(z[k] for k in ('i','j')):z for z in R['incident_near_pairs']}
    idx=[(i,j) for i,j in itertools.combinations(range(91),2) if (i in A)!=(j in A)];found=set()
    all_good=set()
    vectors=[(vec(a[2]),perp(vec(a[2]))) for a in P]
    r=J(R['match_area_radii'][1]);S=1-I.sqrt(1-(4-I.pi)*r*r)
    for i,j in idx:
        d=sub(P[j],P[i]);Q=q(P[i][2]-P[j][2]);h=(1+Q)/2
        test=[abs(dot(u,d))-h for u in vectors[i]+vectors[j]]
        H=mxd(test);L=max(lo(t) for t in test)
        if H<mp.mpf('.001'):
            t=V[i,j];found.add((i,j))
            v=r*(Q-1);printed(t['round_relief'],v,'1e-10');printed(t['equal_area_relief'],S*h,'1e-10')
            printed(t['slack'],I.mpf([L,H]),'1e-12')
            if lo(v)>mp.mpf('.01'):all_good.add((i,j))
            else:assert hi(v)<mp.mpf('.01')
        else:
            assert L>mp.mpf('.001'),(i,j,L,H)
    assert found==set(V)
    return dict(incident_pairs_checked=len(idx),near_count=len(found),above_point01=len(all_good),
                directly_softened_groups=[g[0] for g in G if any(i in g or j in g for i,j in all_good)])

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    p=d/'rounding.json';R=json.loads(p.read_bytes())
    nb=Path('autoresearch/common/official_v20.ipynb')
    src=Path(__file__).parent / 'inputs' / 'near_miss_91.csv'
    gp=Path(__file__).parent / 'inputs' / 'geometry_report.json'
    assert R['source_sha']==sha(src)=='40b3a6084dd02b3d3f3aab1da863ac157220aae256878f0d93e83bd76a437f69'
    assert R['group_sha']==sha(gp)=='7fe8a205fe321bc0cd2e7d563db83c1b9671b8529bfd906d74e46ab08fa50545'
    assert R['official_sha']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    routes,P=input_check(src);W=J(R['source_width_outer'])
    for a in (0,1):
        m=mnd([x[a]-q(x[2])/2 for x in P]);M=mxd([x[a]+q(x[2])/2 for x in P])
        assert M-m<lo(W)
    U=R['groups'];G=[x['labels'] for x in U]
    S=json.loads(gp.read_bytes())['benchmark'];assert [set(g) for g in G]==[set(q0[1]) for q0 in S['groups']]
    assert len(set.union(*(set(g) for g in G)))==50
    assert max(hi(abs(P[i][2])) for g in G for i in g)<1.e-5
    output=[]
    for o,g in zip(U,G):
        assert min(lo(P[j][1]-P[i][1]) for i,j in zip(g[:-1],g[1:]))>mp.mpf('.9999')
        A=[];C=[];F0=[];M0=[];rsoft=J(R['match_area_radii'][1])
        for z in o['flat']:
            r0=J(z['lower_r']);r1=J(z['upper_geometric_threshold']);m=J(z['m']);t=J(z['tau'])
            margin=plt(P,g,r0,m,t);i,j=z['active_pair']
            assert hi(bwidth(P[i],r1,t)+bwidth(P[j],r1,t)-abs(P[i][0]-P[j][0])-2*m)<0
            assert margin>0 and plt(P,g,rsoft,J('.020'),J('.10'))>0
            A.append(dict(m=z['m'],tau=z['tau'],r_min=z['lower_r'],r_upper=z['upper_geometric_threshold'],
                          flat_interval_guard=out(margin)))
        for z in o['pitch']:
            r=J(z['floor_radius'] if z['floor_radius'] is not None else .5)
            b=pitch(P,g,r,J(z['m']))
            assert lo(b)>mp.mpf(str(z['target']))
            printed(z['necessary_side_at_floor'],b,'2e-10')
            assert lo(disk_pitch(P,g,J(z['m'])))>=mp.mpf(str(z['disk_side_floor']))
            C.append(dict(target=z['target'],m=z['m'],floor_radius=z['floor_radius'],bound=out(lo(b))))
        k=o['disk_x_motion_floor']
        if k:assert lo(disk_pitch(P,g,J(k)))>mp.mpf('9.98')
        for z in o['movement_curve']:
            m=z['plateau_motion_floor']
            if m:assert plt(P,g,J(z['r']),J(m),J('.10'))>0
            assert z['combined_motion_floor']==max(k,m)
            M0.append(z['combined_motion_floor'])
        assert [(z['i'],z['j']) for z in o['features']]==list(zip(g[:-1],g[1:]))
        F0=[face(P,z) for z in o['features']]
        output.append(dict(first_label=g[0],flat_checks=A,pitch_checks=C,edge_exits=F0,
                           disk_motion_floor=k,combined_curve=M0))
    K=[]
    for g,r in zip(R['goals'],R['match_area_radii']):
        scale=I.sqrt(1-(4-I.pi)*J(r)**2)
        assert hi(scale*W)<=mp.mpf(str(g))
        overlaps=[]
        for chain in G:
            bad=0
            for i,j in zip(chain[:-1],chain[1:]):
                D=sub(P[j],P[i]);z=scale*scale*(D[0]*D[0]+D[1]*D[1])
                assert hi(z)<1 or lo(z)>1
                bad+=int(hi(z)<1)
            overlaps.append(bad)
        K.append(dict(target=g,r=r,scale=out(hi(scale)),outer=out(hi(scale*W)),
                      center_motion=out(max(hi((1-scale)*abs(p[a])) for p in P for a in (0,1))),
                      true_unit_disk_overlaps_per_chain=overlaps))

    Y=incident_audit(P,G,R)
    e=J(1)/450;r=J(R['match_area_radii'][1])
    slit=lambda r:1-2*r+I.sqrt(4*r*e-e*e)
    example=dict(equal_pitch_shortfall='1/450',parallel_transverse_at_matched_r=out(lo(slit(r))),
                 parallel_transverse_at_full_disk=out(lo(slit(J('.5')))))
    r0=J(R['match_area_radii'][1])
    neighbour_relief=max(hi(r0*(q(P[i][2]-P[j][2])-1)) for g in G for i,j in zip(g[:-1],g[1:]))

    out0=dict(source_sha=sha(src),primary_sha=sha(p),four_parser_source=routes,
              area_scaling=K,groups=output,incidents=Y,parallel_pair_control=example,
              max_archived_chain_face_relief=out(neighbour_relief),
              combined_motion_sum=[out(sum(mp.mpf(str(g['combined_curve'][i])) for g in output))
                                   for i in range(len(output[0]['combined_curve']))])
    (d/'audit.json').write_text(json.dumps(out0,indent=2)+'\n')
    print(K,Y,out0['combined_motion_sum'],flush=True)

if __name__=='__main__':main()
