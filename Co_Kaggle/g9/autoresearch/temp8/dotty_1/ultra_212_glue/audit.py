"""Four route audit and independent direct SAT/quadtree aperture covering."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_190_y.aperture import Aperture
from .glue import BASE,V20,E,NB,around,axes,coupled,verts
from .spin import rotation_guard
from ..ultra_58_crossweave.receipt import audit

def footprints(P,g,lo,hi,guard=None):
    c=(lo+hi)*.5;r=(hi-lo)*.5
    Z=[]
    for j,p in enumerate(P):
        a=p[2];u=np.abs(axes(a))
        t=.5-u@r[g[j]]-2*E
        if guard is not None:t-=guard[j]
        if min(t)>0:Z.append(np.r_[p[:2]+c[g[j]],a,t])
    return np.array(Z)

def read(path):
    p=path/'report.json'
    return json.loads(p.read_bytes()),hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args();R=args.root
    w=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(w.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D=dict(groups(w));summary=[];cases=[]
    for name,spin in (('run','spin'),('grid_box','grid_spin')):
        F,M=read(R/name);G,N=read(R/spin)
        n=F['n'];L=F['width'];assert n==G['n'] and L==G['width']
        P=around(np.array(D[n],float),L);d=F['control']['witness']
        cp=audit(R/name/d['file'],3.46)
        exist=audit(R/name/'owned_control'/F['own']['file'],L)
        assert cp['n']==9 and exist['n']==211
        assert F['control']['frozen_capacity']==0 and F['control']['arbitrary_bearing_cap']==1
        assert F['control']['interleaving']['module_boxes_interleaving']>0
        t0=[]
        ov=Aperture()
        try:
            for q in F['records']:
                g=np.asarray(q['labels'],int)
                lo=np.array(q['lo']);hi=np.array(q['hi'])
                assert q['cap']==0 and q['aperture']['options']==0
                if name=='grid_box':
                    cases.append((L,footprints(P,g,lo,hi)))
                    t0.append((len(cases)-1,q['geometry'],q['radius']))
            spins=[]
            for q in G['records']:
                assert q['capacity']==0 and q['aperture']['options']==0
                r=next(k for k in F['records'] if k['geometry']==q['geometry'] and k['radius']==.5)
                g=np.asarray(r['labels'],int);tau=np.deg2rad(q['degrees'])
                if name=='grid_box':
                    guard=rotation_guard(P,g,tau);lo,hi,*_=coupled(ov,P,g,L,.50,rotation_guard=guard)
                    cases.append((L,footprints(P,g,lo,hi,guard)))
                    t0.append((len(cases)-1,q['geometry'],q['degrees']))
                spins.append(q['extrema'])
        finally:ov.close()
        summary.append(dict(width=L,translations=len(F['records']),spins=len(G['records']),
                     max_shift=max(q['coupled']['iterations'][-1]['max_motion'] for q in F['records']),
                     max_shift_spin=max(spins),control=cp,original=exist,
                     primary_sha=M,spin_sha=N,quadtree_labels=t0))
    al=R/'cover_input.dat';exe=R/'cover'
    with al.open('w') as f:
        print(len(cases),file=f)
        for i,(L,H) in enumerate(cases):
            print(i,len(H),NB,L,file=f);np.savetxt(f,H,fmt='%.17g')
    subprocess.run(['g++','-O3','-std=c++17',str(Path(__file__).with_name('cover.cpp')),'-o',str(exe)],check=True)
    txt=subprocess.run([str(exe),str(al)],check=True,capture_output=True,text=True).stdout
    rows=[[int(k) for k in row.split()] for row in txt.splitlines()]
    assert len(rows)==len(cases)
    out=dict(records=summary,quadtree=dict(models=len(rows),closed=sum(r[1]==0 for r in rows),
             bins_per_model=NB,cells=sum(r[3] for r in rows),unclosed_rows=[r for r in rows if r[1]>0]))
    (R/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['quadtree'],flush=True)

if __name__=='__main__':main()
