"""Audit the residual physical 10-chord lock and prioritize exact alternate starts."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact
from autoresearch.temp8.dotty_1.n115_material_transport.transport import wrap,routes
from autoresearch.temp8.dotty_1.n58_chord_disjunction.motion_audit import clipped_chord
EPS=5e-10
def interval_locks(q):
    t=abs(wrap(q[:,2]));h=.5*(np.cos(t)-np.sin(t))
    A=[];peaks=[]
    for a in range(2):
        x=q[:,a];kn=np.sort(np.r_[x-h,x+h]);ts=np.r_[kn,(kn[:-1]+kn[1:])*.5]
        yes=(x-h<=ts[:,None]+2e-10)&(x+h>=ts[:,None]-2e-10)
        num=yes.sum(axis=1);peaks.append(int(num.max()))
        S=set()
        for row in yes[num>=10]:
            G=tuple(map(int,np.flatnonzero(row)))
            S.update(itertools.combinations(G,10))
        for g in S:
            J=np.asarray(g)
            for e in (0.,.01,.05,.1,.176,.25):
                f=np.minimum(np.pi/4,t+e+1e-14)
                H=.5*(np.cos(f)-np.sin(f))-EPS
                l=float(max(x[J]-H[J]));u=float(min(x[J]+H[J]))
                if u<=l:continue
                mid=.5*(l+u);ch=[clipped_chord(q[i],a,mid)for i in g]
                assert all(x>1.-1e-9 for x in ch)
                A.append(dict(axis=a,bearing_radius=e,center_component_radius_strict=.5*(u-l),labels=g,
                              fixed_test_ordinate=mid,exact_by_polygon_chord_sum=float(sum(ch)),
                              current_chords=ch,positions=q[J].tolist()))
    return peaks,sorted(A,key=lambda r:(r['bearing_radius'],-r['center_component_radius_strict'],r['labels']))
def snapshots(D):
    out=[]
    base=json.loads((D/'run'/'receipt.json').read_text())
    for r in base['runs']:
        for a in r['arms']:
            if 'witness' in a:out.append(('run',a['witness']))
    for L in ('advance_run','continuation_run'):
        d=json.loads((D/L/'receipt.json').read_text())
        for r in d['tracks']:
            for a in r['proposals']:
                if 'verify' in a:out.append((L,a['verify']))
    return out
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('archive',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(exist_ok=True,parents=True)
    records=[];poses={}
    for folder,w in snapshots(z.archive):
        if w['side'] is None:continue
        rel=Path(folder)/w['csv'];path=z.archive/rel
        assert hashlib.sha256(path.read_bytes()).hexdigest()==w['sha256']
        [(n,raw)]=list(groups(path));assert n==91
        p=center(np.asarray(raw,float));peaks,E=interval_locks(p)
        records.append(dict(path=str(rel),side=w['side'],four_route_sha256=w['sha256'],flat_chord_depth=peaks,
                           motion_radii=[dict(a=q['axis'],tau=q['bearing_radius'],rho=q['center_component_radius_strict'])for q in E]))
        poses[str(rel)]=(p,raw,w,E)
    records.sort(key=lambda q:q['side'])
    b=records[0];p,raw,w,E=poses[b['path']]
    expand=(1+1.1e-7)*(1+w['center_expansion'])
    v=p.copy();v[:,:2]/=expand
    l,d,r,t=bounds(v)
    L=max(r-l,t-d)
    retry=[]
    for a in records:
        if max(a['flat_chord_depth'])>=10:continue
        q,raw0,w0,x=poses[a['path']]
        retry.append(dict(**a,near_contact_added_vs_best=len(contact(q)-contact(p)),near_contact_lost_vs_best=len(contact(p)-contact(q))))
        if len(retry)>=5:break
    B=dict(summary='width <10 impossible around the best fixed contact phase when a guaranteed common line has at least ten physical unit chords',
          exact_best=dict(**b,recheck=routes(91,raw),locks=E),
          undo_only_uniform_center_guard=dict(factor=expand,geometric_bbox_span_not_legal_claim=L,width_before_undo=b['side']),
          nearest_nonlocked_alternatives=retry,geometry_inventory=records)
    (D/'receipt.json').write_text(json.dumps(B,indent=2)+'\n')
    print(b['path'],b['side'],'before explicit padding',L,'nonlocked',[(a['path'],a['side'])for a in retry[:3]])
if __name__=='__main__':main()
