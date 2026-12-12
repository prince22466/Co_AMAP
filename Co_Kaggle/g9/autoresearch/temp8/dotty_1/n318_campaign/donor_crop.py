"""Finite bearing / continuous offset rigid crops of nearby larger S13 donors."""
import argparse, hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash
from .projection import PIN
from ..contact_branches.branches import serialization

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    z.out.mkdir(parents=True,exist_ok=True)
    b={n:np.array(r,float) for n,r in groups(z.baseline) if 325<=n<=370}
    exe=z.out/'donor_crop.bin'
    subprocess.run(['g++','-std=c++17','-O3',str(Path(__file__).with_suffix('.cpp')),'-o',str(exe)],check=True)
    req=[]
    for n,p in sorted(b.items()):
        for L in (17.9844,17.99995):
            for deg in range(0,90,3):
                req.append((n,p,L,deg))
    rows=[]
    for n,p,L,deg in req:
        rows.append(f'{n} {L} {math.radians(deg):.17g}\n')
        rows.extend(' '.join(format(v,'.17g') for v in x)+'\n'for x in p)
    reply=subprocess.run([str(exe.resolve())],input=''.join(rows),capture_output=True,check=True,text=True).stdout.splitlines()
    out=[]
    best={}
    for (n,p,L,deg),r in zip(req,reply,strict=True):
        count,x,y=map(float,r.split());s=math.radians(deg)
        q=p.copy();q[:,:2]=p[:,:2]@np.array([[math.cos(s),math.sin(s)],[-math.sin(s),math.cos(s)]])
        q[:,2]+=s; q[:,:2]-=[x,y]
        hh=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))
        # Independent actual physical envelope; guard padding is already in C++.
        ok=(np.min(q[:,:2]-hh[:,None],axis=1)>=-1e-10)&(np.max(q[:,:2]+hh[:,None],axis=1)<=L+1e-10)
        assert int(ok.sum())==count,(n,L,deg,r,int(ok.sum()))
        idx=np.flatnonzero(ok)
        rec=dict(donor=n,side=L,deg=deg,n_retained=int(count),crop_origin=[x,y])
        out.append(rec)
        if int(count)>best.get(L,(-1,None,None))[0]:best[L]=(int(count),rec,q[idx].copy())
    wins=[]
    for L,(count,rec,q) in best.items():
        name=f'best_{L}.csv'
        routes=serialization(z.out/name,q)
        # Rotation can move tight original pairs into floating overlap.
        # If so, apply tiny center-only padding and check the new width.
        if not all(routes.values()):
            q[:,:2]*=1+1e-10
            routes=serialization(z.out/name,q)
        wins.append({**rec,'csv':name,'routes':routes,'sha256':hashlib.sha256((z.out/name).read_bytes()).hexdigest()})
    result=dict(scope='finite bearings; all placements at each tested bearing; only rigid crop',
                baseline_sha=PIN,donors=len(b),runs=len(out),best=wins,all_results=out)
    (z.out/'crop_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='all_results'},indent=2))
if __name__=='__main__':main()
