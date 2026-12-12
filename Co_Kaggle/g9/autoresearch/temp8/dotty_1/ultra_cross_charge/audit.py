"""Independent integer charge enumeration and pinned physical-witness audit."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
from ..ultra_58_crossweave.receipt import audit as v20_audit

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fronts(m):
    # Alternate distance-to-cut formulation, no calls into calibrate.py.
    t=2*m;k=t+1
    sites=[(2*i+1, 0 if i<m or i>=m+2 else 1) for i in range(k+1)]
    sites += [(2*i+2,2) for i in range(k) if i<m-1 or (m+1<i<2*m+1)]
    def triple(Q):return tuple(sum(phase==j for p,phase in Q) for j in range(3))
    # p is twice the center; q is four times band/crop start;
    # strip center is (q+2)/4. Two open unit intervals hit iff centers <1 apart.
    U={triple([(p,j) for p,j in sites if abs(2*p-q-2)>=4]) for q in range(4*k+1)}
    V={triple([(p,j) for p,j in sites if 2*p-q>=2 and q+4*k-2>=2*p]) for q in range(5)}
    mat=((1,0,0),(0,1,1),(0,1,0))
    def cap(S):return max(sum(x[i]*y[j]*mat[i][j] for i,j in itertools.product(range(3),repeat=2)) for x,y in itertools.product(S,repeat=2))
    return cap(U),cap(V)

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    p=d/'calibration.json';J=json.loads(p.read_bytes())
    nb=Path('autoresearch/common/official_v20.ipynb')
    assert J['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    for C in J['scale']:
        m=C['m'];K=2*m+1
        assert fronts(m)==(C['straight_count'],C['crop_count'])==(K*K-4,K*K-8)
    checked=[]
    def physical(f,z):
        zpath=f/z['file'];assert sha(zpath)==z['sha']
        A=v20_audit(zpath,z['bound'])
        assert json.loads(json.dumps(A))['routes']==z['routes']
        assert A['n']==z['n']
        checked.append((str(zpath.relative_to(d)),z['sha'],z['n'],A['side']))
    for m,C in J['cases'].items():
        k=2*int(m)+1
        assert C['donor_count']==(k+1)**2-8
        assert C['frozen_cross']==(k-1)**2
        assert C['stand_alone_bridges']==[k,k]
        assert C['shared_junction']==1 and C['joint_bridges']==2*k-1
        for arm,count in zip(('donor','frozen_cross','best_straight','best_crop','joint_retile'),
                             (C['donor_count'],C['frozen_cross'],k*k-4,k*k-8,k*k)):
            Z=C['physical'][arm];assert Z['n']==count
            physical(d/'physical'/m/arm,Z)
        assert len({z['bound'] for a,z in C['physical'].items() if a!='donor'})==1
    for w,N in [('0.7',36),('0.9',37)]:
        Z=J['narrow'][w];assert Z['n']==N
        physical(d/'narrow'/w,Z)
    for arm in ('vertical','horizontal'):
        Z=J['distinct_joint_claims'][arm];assert Z['n']==37
        physical(d/'distinct_joint_claims'/arm,Z)
    assert J['distinct_joint_claims']['raw_center_distance_squared_rational']=='1/800'
    out=dict(primary_sha=sha(p),pin_sha=J['v20'],scale_exact_cases=len(J['scale']),
             checked_physical=checked,exact_joint_conflict_d2='1/800')
    (d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(len(J['scale']),'rational discrete control envelopes;',len(checked),'four-parser physical witnesses')

if __name__=='__main__':main()
