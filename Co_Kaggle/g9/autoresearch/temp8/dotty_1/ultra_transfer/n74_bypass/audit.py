"""Re-witness geometric chord partitions and all decimal-byte parser results."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from ..n74.audit import check
from .design import P,L,angle,verify_incidence
from .exact_slots import cert
def clip(p,t,axis):
    x,y,a=map(float,p);c,s=math.cos(a),math.sin(a)
    out=[]
    v=[(x+c*u-s*w,y+s*u+c*w) for u,w in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
    for f,g in zip(v,v[1:]+v[:1]):
        d=(g[axis]-f[axis]);u=(t-f[axis])
        if abs(d)>1e-14 and -1e-12<=u/d<=1+1e-12:
            out.append(f[1-axis]+(g[1-axis]-f[1-axis])*(u/d))
    return max(out)-min(out) if out else 0.
def inspect(points,holes,p,paired):
    U=np.array([[[clip(Z,a,d) for a in P] for d in [0,1]] for Z in points[:14]])
    cross=[]
    for d in [0,1]:
        t=[int(j) for j in range(len(P)-1) if any(w[j]>.00000001 and w[j+1]>.00000001 for w in U[:13,d,:])]
        assert t==[q for q in range(7) if d==1 or q!=p-1],t
        cross.append(t)
    sh=np.flatnonzero(U[13,0,:]>1e-8).tolist()
    assert sh==[p-1,p],(p,sh)
    co=np.array([[float(L)-len(P)+sum(h[d]==i for h in holes) for i in range(len(P))] for d in [0,1]])
    dev=U.sum(axis=0)-co;assert np.max(dev)<2e-6,dev
    return dict(high_x_bridged_cuts=cross[0],high_y_bridged_cuts=cross[1],shallow_x_chords=[float(U[13,0,j]) for j in sh],max_geometric_mass_excess=float(np.max(dev)),one_probe_highs=[int(sum(np.count_nonzero(U[i,d,:]>1e-8)==1 for i in range(13))) for d in [0,1]],paired=paired)
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);z=a.parse_args();d=z.dir
 payloads={k:(d/(k+'.json')).read_bytes() for k in ('receipt','released','exact_slots')}
 a,b,c=[json.loads(payloads[k]) for k in ('receipt','released','exact_slots')]
 b={(z['i'],z['j']):z for z in b};c={(z['i'],z['j']):z for z in c}
 for v in a['profiles'].values():
    for t in v:
        raw=t['counts'];verify_incidence((tuple(raw[0]),tuple(raw[1]),tuple(raw[2]),raw[3],raw[4]))
 stats=[]
 for r in a['geometry_trials']:
    if not r.get('seed'):continue
    ix=(r['i'],r['j']);s=r['seed'];steps=[a['profiles'][m][n]['counts'] for m,n in zip('xy',ix)]
    p=steps[0][3]
    assert cert(s)=={k:v for k,v in c[ix].items() if k not in ('i','j')} or json.dumps(cert(s))==json.dumps({k:v for k,v in c[ix].items() if k not in ('i','j')})
    base=check(s['tiles']); assert all(v<=float(L)+1e-8 for v in base['sides'])
    after=b[ix];released=check(after['raw_witness']);final=check(after['witness'])
    assert final['sides']==[float(u) for u in after['routes']]
    stats.append(dict(profile=ix,seed_geometry=inspect(s['tiles'],s['holes'],p,True),released_geometry=inspect(after['raw_witness'],s['holes'],p,True),seed_witness=base,released_witness=released,final_witness=final,rational_invariant_cap=c[ix]['strict_rational_site_upper']))
  # Reconfirm pinned parser validity for both the analytic and fitted five-square control.
 out=dict(hashes={k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()},
      analytic_control=check(a['positive']['witness']),fitted_control=check(a['control_fit'][0]['rows']),cases=stats)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
