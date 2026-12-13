"""n327: a common pinwheel switch between two 5x5 chambers."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=18.578782190151947
L=18.583782190151947
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='326'])
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
np.set_printoptions(precision=7,suppress=True,linewidth=150)


from .markers import exact,registration
L0=15+5/np.sqrt(2)
T=np.r_[40:65,105:130]
assert np.array_equal(np.flatnonzero(abs(A[:,2])>.01),T)
assert np.max(abs(abs(A[T,2])-np.pi/4))<1e-10
assert abs(verts(A).max()-L0)<1e-10

def armlayout(w,hand=0,spin=0):
 # Dilation 1+epsilon for interior stability. Allocate the remaining extra side
 # to two counter-running grid dislocations at x=9.5+ and y=8.5+.
 g=1.0000002;pad=1.e-6
 delta=w-2*pad-L0*g
 P=A.copy();P[:,2]=0.;P[T,2]=np.pi/4.
 if hand:
    P[138,:2]=[9.5,8.5+(L0-18)] # correction to old phase
 P[:,:2]=P[:,:2]*g+pad+np.c_[P[:,0]>9.53,P[:,1]>8.53]*delta
 if spin:
    P[30,2]=spin;P[65,2]=-spin
    b=(np.cos(spin)+np.sin(spin)-1)*.5
    P[30,:2]+=b;P[65,:2]-=b
 return P

def measure(p):
 i,j=np.triu_indices(len(p),1)
 g=sat_pairs(p,p,i,j)
 v=verts(p);wall=min(v.min(),W-v.max())
 return dict(n=len(p),tilted=int(np.sum(abs(p[:,2])>1e-8)),wall=wall,minimum_gap=g.min(),
             pairs=len(i),hits=[[int(x),int(y),h]for x,y,h in zip(i,j,g) if h<0])
def audit(path,p,markers):
 result=measure(p)
 assert result['wall']>1e-6 and result['minimum_gap']>1.9e-7 and not result['hits']
 z=audit_control(path,p,W)
 assert len(z['routes'])==4 and z['n']==326 and z['side']<=W
 z['sha256']=sha(path/z['file']);result['verified']=z
 Z=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2.)
 locs=np.stack(np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing='ij'),axis=-1).reshape(-1,2)@Z
 for k,xy in zip([40,105],markers['centers_milli']):
    target=np.array(xy)*.001+locs
    block=p[k:k+25,:2]
    near=np.max(abs(target[:,None,:]-block[None,:,:]),axis=2)
    assert np.max(near.min(0))<.001 and np.max(near.min(1))<.001
 return result
def main():
 d=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
 data=dict(board='b1f4a4e',pins=pins,source=verts(A).max(),incumbent=L,gate=W,score_offer=False)
 spin=np.deg2rad(2.5)
 c=armlayout(W)
 held=armlayout(W,0,spin)
 moved=armlayout(W,1,spin)
 reg=registration()
 data['markers']=reg
 data['physical']={k:audit(d/k,p,reg)for k,p in [('rigid',c),('held',held),('switched',moved)]}
 trial=measure(np.vstack((moved,held[138])))
 assert len(trial['hits'])==1 and trial['hits'][0][:2]==[138,326]
 data.update(simultaneous_trial=trial,phase_motion=(moved[138]-held[138]).tolist(),proof=exact())
 (d/'receipt.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 print([(k,v['verified']['side'],v['tilted'])for k,v in data['physical'].items()])
 print('simultaneous',trial)
 print('proof',data['proof']['position_cells'],len(data['proof']['forced_collision_0']))
 print('cpu',process_time()-tick)
 assert process_time()-tick<100
if __name__=='__main__':main()

