"""POST-HOC only: summarize contact networks, never export target coordinates."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from refit import separating_axes
from transfer import read,length
from choose import align
from cavity import half
def desc(p):
    p=align(p);n=len(p)
    a=np.degrees((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4);t=abs(a)>5
    i,j=np.triu_indices(n,1);u,h=separating_axes(p,i,j);g=((p[i,:2]-p[j,:2])*u).sum(1)-h
    result=dict(n=n,side=length(p),tilted=int(t.sum()),signed_tilt_degrees=sorted(np.round(a[t],2).tolist()),contacts={})
    for tol in [1e-5,.015,.05]:
        A=np.zeros((n,n),bool);A[i[g<tol],j[g<tol]]=True;A|=A.T.copy()
        summ={}
        for name,ids in [('tilted',np.where(t)[0]),('axis',np.where(~t)[0])]:
            sub=A[ids][:,ids]
            nc,labels=connected_components(csr_matrix(sub))
            comps=[]
            for k in range(nc):
                v=ids[labels==k];vv=A[v][:,v]
                # Relative to diagonal of enclosing square: is this a long strip?
                centers=p[v,:2];ev=np.linalg.eigvalsh(np.cov(centers.T)) if len(v)>1 else np.zeros(2)
                ht=half(p[v,2,None]);L=length(p);wallmask=np.c_[centers-ht,L-centers-ht]<tol
                comps.append(dict(size=len(v),internal_edges=int(vv.sum()//2),edges_other=int(A[v][:,~t if name=='tilted' else t].sum()),
                    span=np.round(np.ptp(centers,axis=0),3).tolist(),pcs=np.round(ev,3).tolist(),walls_touched=wallmask.any(0).tolist(),
                    degrees=sorted(vv.sum(0).tolist())))
            summ[name]=sorted(comps,key=lambda r:-r['size'])
        summ['axis_axis']=int(A[~t][:,~t].sum()//2);summ['mixed']=int(A[t][:,~t].sum());summ['tilt_tilt']=int(A[t][:,t].sum()//2)
        result['contacts'][str(tol)]=summ
    return result
if __name__=='__main__':
    src,blind,out=map(Path,sys.argv[1:4]);data=read(src,[28,29]);r=dict(donor=desc(data[28]),target_diagnostic_only=desc(data[29]),blind=desc(read(blind,[29])[29]));out.write_text(json.dumps(r,indent=2))
    for k,z in r.items():
        h=z['contacts']['1e-05'];print(k,z['signed_tilt_degrees'],dict((n,h[n]) for n in ('axis_axis','mixed','tilt_tilt')),[(c['size'],c['internal_edges'],c['edges_other'],c['span'],c['walls_touched']) for c in h['tilted']],[(c['size'],c['span']) for c in h['axis']])
