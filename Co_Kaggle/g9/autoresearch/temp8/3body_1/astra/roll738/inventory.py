"""Frozen donor-only inventory for 32e310b3. No target-group poses are read."""
from pathlib import Path
import numpy as np
import csv, io, json, hashlib, sys, time
from scipy.spatial import cKDTree
from transfer_patch import serialize, verify, group
from transfer import length
from choose import align
from cavity import half
from refit import separating_axes
from decimal import Decimal as DD

def sha(b):return hashlib.sha256(b).hexdigest()

def verified(o,name,q):
    b=serialize(q)
    v=verify(b,len(q))
    assert all(t['reason']=='ok' for t in v.values()),v
    (o/name).write_bytes(b)
    return dict(count=len(q),sha256=sha(b),file=name,v20=v)

def guard(q):
    y=q.copy();y[:,:2]*=1+3e-8
    return y

def donor(src,n,o):
    assert n in (148,149)
    raw=group(src,n)
    rows=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in rows]==list(range(n))
    w=align(np.array([[float(r[j]) for j in ('x','y','angle')] for r in rows]))
    return w,dict(source_sha=sha(raw),width=length(w),guard=verified(o,'donor%d.csv'%n,guard(w)))

def assembly(a,b,swap,mask):
    # Larger room (149) lower left; smaller room (148) upper right.
    L=max(length(a),length(b))+15
    p=a.copy()
    if swap:
        p[:,0]=length(a)-p[:,0]; p[:,2]=np.pi-p[:,2]
    q=b.copy();q[:,:2]+=L-length(q)
    nw=np.array([[i+.5,L-15+j+.5,0.] for i in range(15) for j in range(15)
                        if not (mask==0 and i>=12 and j<3)])
    se=np.array([[L-15+i+.5,j+.5,0.] for i in range(15) for j in range(15)
                        if not (mask==1 and i<3 and j>=12)])
    z=np.r_[p,q,nw,se]
    assert len(z)==738
    return z

def inventory(a):
    angle=a[:,2]
    tilt=np.flatnonzero(abs(np.cos(2*angle))<1e-6)
    up=np.flatnonzero(abs(np.sin(2*angle))<1e-6)
    info=dict(tilted=tilt.tolist(),upright=len(up),present=False)
    if len(tilt)<12:return info
    pos=a[tilt,:2]
    # Require a same-bearing diagonal train, with consecutive face contacts
    # and a common normal supporting the two upright staircase tips.
    point=np.mean(pos,axis=0)
    _,_,V=np.linalg.svd(pos-point,full_matrices=False)
    t=np.array([1.,np.sign(V[0,0]*V[0,1])])/np.sqrt(2.)
    n=np.array([-t[1],t[0]])
    dev=np.max(abs((pos-point)@n))
    step=np.max(abs(np.diff(np.sort(pos@t))-1))
    info.update(normal=n.tolist(),tangent=t.tolist(),max_deviation=dev,max_pitch_error=step)
    if dev>1e-6 or step>1e-6:return info
    ii=np.repeat(up,len(tilt));jj=np.tile(tilt,len(up));d=a[ii,:2]-a[jj,:2]
    unit,h=separating_axes(a,ii,jj)
    gap=(unit*d).sum(axis=1)-h
    dg=d@n; x=d@t
    ok=(abs(abs(dg)-(.5+1/np.sqrt(2)))<1e-6)&(abs(x)<=.5+1e-6)&(abs(gap)<1e-6)
    flanks=[]
    for sign in (-1,1):
        ids=np.flatnonzero(ok&(dg*sign>0))
        flanks.append(dict(sign=sign,tips=np.unique(ii[ids]).tolist(),
              contacts=[[int(ii[r]),int(jj[r]),float(gap[r]),float(x[r])] for r in ids]))
    info['flanks']=flanks
    info['present']=min(len(g['tips']) for g in flanks)>=8
    return info

def main(src,o):
    a,d149=donor(src,149,o);b,d148=donor(src,148,o)
    meta=dict(registration='32e310b3',d149=d149,d148=d148,seeds=[])
    for swap in range(2):
        for mask in range(2):
            q=assembly(a,b,swap,mask)
            r=verified(o,'seed%d%d.csv'%(swap,mask),guard(q))
            r.update(swap=swap,mask=mask,raw_width=length(q))
            meta['seeds'].append(r)
    inv=[inventory(assembly(a,b,swap,0)[:149]) for swap in range(2)]
    meta.update(inventory=inv,gate=all(x['present'] for x in inv),cpu=time.process_time())
    (o/'inventory.json').write_text(json.dumps(meta,indent=2)+'\n')
    print([(r['file'],r['v20']['decimal']['side']) for r in meta['seeds']])
    print(inv[0])
    print('gate',meta['gate'],'CPU',meta['cpu'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
