"""Saved-byte exact width and a conditioned 10-square central-chord diagnostic."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak

def chains(p,k):
    t=abs(wrap(p[:,2]));x=p[:,k]
    h=.5*(np.cos(t)-np.sin(t))
    Z=np.r_[x-h,x+h]
    M=(x-h<=Z[:,None]+2e-10)&(x+h>=Z[:,None]-2e-10)
    C={tuple(np.flatnonzero(m).tolist())for m in M if int(m.sum())==10}
    r=[]
    for a in (0.,.05,.10):
        b=np.minimum(t+a+1e-14,np.pi/4)
        hh=.5*(np.cos(b)-np.sin(b))-3e-10
        x0=[]
        for v in C:
            i=list(v);L=float(max((x-hh)[i]));R=float(min((x+hh)[i]))
            if L<R:x0.append((.5*(R-L),.5*(R+L),v))
        if x0:
            s,m,v=max(x0);r.append(dict(angle_guard=a,strict_per_component_center_guard=s,common_ordinate=m,labels=v))
    return dict(max_flat_chord_count=int(M.sum(1).max()),sets_of_ten=len(C),guarded_centers=r)
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);z=a.parse_args();D=z.archive
    out=[]
    for p in sorted(D.glob('*.csv')):
        [(n,raw)]=list(groups(p));P=np.array(raw,float);assert n==84
        R=routes(n,raw);assert all(t['side']for t in R.values())
        out.append(dict(path=p.name,side=max(float(t['side'])for t in R.values()),
            true_load=[peak(P,a)for a in (0,1)],flat=[chains(P,k)for k in (0,1)]))
    (D/'chord_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(a['path'],[(k['sets_of_ten'],[(z['angle_guard'],z['strict_per_component_center_guard'])for z in k['guarded_centers']])for k in a['flat']])for a in out])
if __name__=='__main__':main()
