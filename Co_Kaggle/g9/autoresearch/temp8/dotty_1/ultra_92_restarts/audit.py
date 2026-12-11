"""Independent high-precision audit for the guarded shortlist and exact CSV inputs."""
import argparse, itertools, json, math
from pathlib import Path
import mpmath as mp
from .triage import contacts,pose,sha,routes,minimum

def run(root,output):
    D=json.loads((output/'geometry_report.json').read_text())
    mp.mp.dps=70
    T={};clocks={}
    for role,J in D.items():
        path=root/J['path']
        assert sha(path)==J['sha']
        p,raw=pose(path)
        v=routes(path)
        assert v=={k:tuple(x) for k,x in J['input_routes'].items()}
        assert all(w[2] is not None for w in v.values())
        w=[[mp.mpf(s) for s in r] for r in raw]
        f=mp.pi/2
        t=[min(mp.pi/4,abs(a+f/2-mp.floor((a+f/2)/f)*f-f/2)+mp.mpf('.1')) for x,y,a in w]
        h=[(mp.cos(e)-mp.sin(e))/2 for e in t]
        rel=[]
        for a,g,l,u in J['groups']:
            low=max(w[j][a]-h[j] for j in g)
            hi=min(w[j][a]+h[j] for j in g)
            m=(hi-low)/2
            assert mp.mpf((u-l)*.5)<m,(role,m,u-l)
            rel.append(float(m))
        H=minimum(J['groups'],91)
        assert H[0]==J['hitting']['0.100']['0.000'] and not H[2]
        T[role]=dict(csv=J['path'],verified_all_four=True,hit_set=H[1],
                     smallest_guard_gap=min((r-(u-l)*.5 for r,(a,g,l,u) in zip(rel,J['groups'])),default=None),
                     precise_radii=[float(a) for a in rel])
        clocks[role]=contacts(p)
    pairs=[]
    for a,b in itertools.combinations(clocks,2):
        pairs.append(dict(pair=[a,b],a_only=len(clocks[a]-clocks[b]),b_only=len(clocks[b]-clocks[a])))
    out=dict(precision_digits=mp.mp.dps,core_check=T,contact_pairs=pairs)
    (output/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(T,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();run(p.archive,p.out)
