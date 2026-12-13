"""Finite two-stage guillotine test using heterogeneous rectangles."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from closure import load,side,relax_contacts
from pinwheel import normalize,rotated
from pilot import half
from refit import checks

PAD=5e-8

def catalog(layouts):
    pieces=[]
    for w in range(1,34):
        for h in range(1,34):
            pieces.append((float(w),float(h),w*h,('grid',w,h),None))
    for n,q in sorted(layouts.items()):
        for a in (0.,.04,.12,.27,np.pi/4):
            q0,A,B=normalize(rotated(q,a))
            for z,t in enumerate((q0,rotated(q0,np.pi/2))):
                w,h=(A,B) if z==0 else (B,A)
                pieces.append((w+PAD,h+PAD,n,('donor',n,a,z),t))
    return pieces

def stacked(W,H,lib,heights):
    idx=np.flatnonzero((lib[:,0]<=W+1e-12)&(lib[:,1]<=H+1e-12))
    high=heights[idx]
    count=lib[idx,2]
    # Mark prefix arg-maxes to recover the actual composition.
    records=np.flatnonzero(count>np.r_[-1,np.maximum.accumulate(count)[:-1]])
    opts=idx[records]
    j=np.searchsorted(heights[opts],H-heights[opts]+1e-12,side='right')-1
    # The catalog starts with an empty rectangle, so j>=0.
    k=int(np.argmax(lib[opts,2]+lib[opts[j],2]))
    i,j=opts[k],opts[j[k]]
    return int(lib[i,2]+lib[j,2]),(int(i),int(j))

def maximize(W,H,pieces,spacing=.04):
    # The empty piece also covers the single-piece case.
    pieces=[(0.,0.,0,('empty',),None),*sorted(pieces,key=lambda r:r[1])]
    lib=np.array([p[:3] for p in pieces])
    heights=lib[:,1]
    widths=np.unique(np.r_[0.,W/2,np.arange(spacing,W/2,spacing),
                            lib[lib[:,0]<=W/2,0],
                            W-lib[(lib[:,0]>=W/2)&(lib[:,0]<=W),0]])
    best=(-1,None)
    multi=0
    for x in widths:
        a,p=stacked(x,H,lib,heights)
        b,q=stacked(W-x,H,lib,heights)
        if a and b:
            multi=max(multi,a+b)
        if a+b>best[0]:
            best=(a+b,(float(x),*[pieces[i] for i in (*p,*q)]))
    return best,len(widths),multi

def packing(recipe,n):
    x,a,b,c,d=recipe
    poses=[]
    for xx,yy,t in ((0,0,a),(0,a[1],b),(x,0,c),(x,c[1],d)):
        w,h,k,label,p=t
        if not k:
            continue
        if p is None:
            p=np.array([(i+.5,j+.5,0.) for i in range(label[1]) for j in range(label[2])])
        else:
            p=p.copy()
            p[:,:2]-=(p[:,:2]-half(p[:,2,None])).min(axis=0)
        p=p.copy()
        p[:,:2]+=[xx,yy]
        poses.append(p)
    return relax_contacts(np.vstack(poses)[:n])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    lib=load(args.baseline)
    pieces=catalog(lib)
    # Independent grid-only control: 2+3 columns filling a 5 × 5 frame.
    grid=[(2.,2.,4,('grid',2,2),None),(2.,3.,6,('grid',2,3),None),
          (3.,2.,6,('grid',3,2),None),(3.,3.,9,('grid',3,3),None)]
    (count,recipe),_,_=maximize(5.,5.,grid)
    assert count==25
    v=checks(packing(recipe,25))
    assert all(t['side'] is not None and float(t['side'])<5.000001 for t in v.values())
    row=np.array([(.5,.5,0.),(1.50000001,.5,0.)])
    testpieces=[k for k in catalog({2:row}) if k[3]==('donor',2,0.,1)]
    (count,mixed),_,_=maximize(2.000001,2.000001,testpieces)
    assert count==4
    vr=checks(packing(mixed,4))
    assert all(t['side'] is not None and float(t['side'])<2.000001 for t in vr.values())
    out=dict(grid_control=v,rotated_control=vr,motifs=len(pieces),targets=[])
    for n in (106,163,219,242,250,282,309,318,367,491,738,794,962):
        L=min(side(lib[n]) if n in lib else math.inf, 1+math.isqrt(n-1))-2e-7
        (count,recipe),cuts,multi=maximize(L,L,pieces)
        r=dict(n=n,limit=L,count=count,nonempty_split_count=multi,split_positions=cuts,pieces=[p[3] for p in recipe[1:]])
        if count>=n:
            q=packing(recipe,n)
            r['v20']=checks(q)
            if all(t['side'] is not None and float(t['side'])<L+1e-7 for t in r['v20'].values()):
                with (args.out/f'offer_{n}.csv').open('w',newline='') as stream:
                    writer=csv.writer(stream)
                    writer.writerow(('id','n','square_id','x','y','angle'))
                    for i,p in enumerate(q):
                        writer.writerow([n*(n-1)//2+i,n,i,*[format(u,'.16g') for u in p]])
        out['targets'].append(r)
    (args.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
