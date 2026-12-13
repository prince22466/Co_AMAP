"""Generate independent tilted row domains separated by a non-axis seam."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from pilot import half
from refit import checks

PITCH=1.+1e-8
G=4e-8

def plane_bounds(L,theta,phi,seam,sign,using):
    c,s=np.cos(theta),np.sin(theta)
    basis=np.array([[c,-s],[s,c]])
    normals=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    wall=[L/2]*4
    if using:
        normals=np.r_[normals,[[sign*np.cos(phi),sign*np.sin(phi)]]]
        wall.append(sign*seam)
    supports=half(theta-np.arctan2(normals[:,1],normals[:,0]))
    return normals@basis,np.asarray(wall)-supports-G

def rows(L,theta,phi,seam,sign,phases,using=True,emit=False):
    a,b=plane_bounds(L,theta,phi,seam,sign,using)
    lim=int(np.ceil(L/np.sqrt(2)))+2
    v=PITCH*(np.asarray(phases)[:,None]+np.arange(-lim,lim+1)[None,:])
    low=np.full(v.shape,-np.inf)
    high=np.full(v.shape,np.inf)
    allow=np.ones(v.shape,dtype=bool)
    for (x,y),z in zip(a,b):
        if abs(x)<=1e-13:
            allow &= y*v<=z
        elif x>0:
            high=np.minimum(high,(z-y*v)/x)
        else:
            low=np.maximum(low,(z-y*v)/x)
    allow &= low<=high
    count=np.zeros(v.shape,dtype=int)
    count[allow]=1+np.floor((high[allow]-low[allow])/PITCH).astype(int)
    i=int(count.sum(axis=1).argmax())
    if not emit:
        return int(count[i].sum()),float(phases[i])
    c,s=np.cos(theta),np.sin(theta)
    out=[]
    for lower,yy,k in zip(low[i],v[i],count[i]):
        if k:
            x=lower+PITCH*np.arange(k)
            out.extend(zip(L/2+x*c-yy*s,L/2+x*s+yy*c,np.full(k,theta)))
    return np.array(out).reshape(-1,3)

def work(L,ns=73):
    angles=np.linspace(-np.pi/4,np.pi/4,ns)
    phases=np.linspace(0,1,24,endpoint=False)
    score=dict(independent=(-1,None),shared=(-1,None),unpartitioned=(-1,None))
    for t in angles:
        count,p=rows(L,t,0.,0.,1,phases,False)
        if count>score["unpartitioned"][0]:
            score["unpartitioned"]=(count,(float(t),p))
    for phi,s in product(np.linspace(np.pi/96,np.pi/4,16),np.linspace(0,.84,17)):
        seam=s*L/2*(np.cos(phi)+np.sin(phi))
        a=np.array([rows(L,t,phi,seam,1,phases) for t in angles])
        b=np.array([rows(L,t,phi,seam,-1,phases) for t in angles])
        i,j=int(a[:,0].argmax()),int(b[:,0].argmax())
        k=int((a[:,0]+b[:,0]).argmax())
        for label,i,j in (("independent",i,j),("shared",k,k)):
            count=int(a[i,0]+b[j,0])
            if count>score[label][0]:
                score[label]=(count,tuple(float(x) for x in (phi,seam,angles[i],a[i,1],angles[j],b[j,1])))
    summary={}
    for k,(n,s) in score.items():
        if k=='unpartitioned':
            t,p=s
            q=rows(L,t,0.,0.,1,[p],False,True)
        else:
            f,d,t,p,u,q0=s
            q=np.r_[rows(L,t,f,d,1,[p],True,True),rows(L,u,f,d,-1,[q0],True,True)]
        v=checks(q)
        assert len(q)==n and all(z['side'] and float(z['side'])<=L for z in v.values())
        summary[k]=dict(count=n,params=s,v20=v)
    return dict(side=L,sampled_seams=272,angle_values=ns,phase_values=len(phases),modes=summary)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    # Positive diagonal control cuts off an empty corner, with true SAT walls.
    L=3.2
    phase=(.5+G-L/2)/PITCH%1
    q=rows(L,0.,np.pi/4,-2.21,-1,[phase],True,True)
    rec=checks(q)
    assert len(q)==9 and q[q[:,1].argmin(),0]>.55 and all(z['side'] and float(z['side'])<=L for z in rec.values())
    reports=[work(L) for L in (13.9920,14.990,17.9844)]
    p.write_text(json.dumps(dict(control_v20=rec,results=reports),indent=2)+'\n')

if __name__=='__main__':
    main()
