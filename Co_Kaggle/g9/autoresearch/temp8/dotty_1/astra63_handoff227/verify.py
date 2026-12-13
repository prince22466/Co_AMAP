"""Arithmetic-only recheck of all 128 lower bounds; no optimizer or feasibility status required."""
from .run import rules, edge_rows, B, q, root
import numpy as np
import itertools,json

def verify(P,proof):
    Z=rules(P)
    tags=[(i,j)for i,j,z in Z if len(z)>1]
    assert [list(t)for t in tags]==proof['selectors']
    results=[]
    for choices in itertools.product(*[range(len(s)) for _,_,s in Z]):
       C=[(i,j,z[d])for (i,j,z),d in zip(Z,choices)]
       M,b,rr,_=edge_rows(P,C,.0005)
       cut=''.join(str(d)for d,(_,_,v)in zip(choices,Z)if len(v)>1)
       assert rr==proof['roles'] and len(rr)==44
       node=proof['branches'][cut]
       def lower(name,cost):
           prices=dict(node[name]['prices'])
           assert all(type(k)==int and type(v)==int and v>=0 and 0<=k<len(M)for k,v in prices.items())
           dual=[prices.get(k,0)for k in range(len(M))]
           out=np.where(M==0,0,np.floor(M*B)-1).astype(np.int64)
           reduced=[int(d)*B**2 for d in cost]
           for ii,jj in zip(*np.nonzero(out)):
               reduced[jj]+=dual[ii]*int(out[ii,jj])
           target=16*sum(min(0,r)for r in reduced)-sum(k*(int(np.ceil(v*B))+1) for k,v in zip(dual,b))
           assert node[name]['bound']==target
           return target
       o=np.zeros(M.shape[1],int);o[-1]=1
       width=lower('width',o)
       if width>15563626*10**12:
           results.append((cut,width));continue
       M=np.vstack([M,o]);b=np.r_[b,15.563626]
       checks=[]
       for key,x,d,need in [('minus_x72',0,-1,-1325),('minus_y72',1,-1,-1855),('y72',1,1,1105)]:
          o*=0;o[2*rr.index(72)+x]=d
          f=lower(key,o); assert f>need*10**15
          checks.append(f)
       results.append((cut,width,*checks))
    assert len(results)==64 and sum(len(r)==2 for r in results)==32
    assert 825**2+545**2<1000**2
    print('Rechecked 64 signed forks: 32 width bounds, 32 body collisions; 128 integer inequalities.')
if __name__=='__main__':
    data=json.loads((root/'receipt.json').read_text())
    P=q.copy()
    for key in ['57','71']:P[int(key),2]=np.deg2rad(data['rotations_deg'][key])
    verify(P,data['proof'])

