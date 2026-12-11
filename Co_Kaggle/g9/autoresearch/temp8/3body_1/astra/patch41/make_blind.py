"""One-way calibration boundary: read only n,x,y, never angle or square_id. Optimizer gets anonymous damaged x/y."""
from pathlib import Path
import numpy as np,csv,hashlib,sys,json
def make(base,key):
 p=np.asarray([[float(r['x']),float(r['y'])] for r in csv.DictReader(open(base)) if int(r['n'])==41])
 rng=np.random.default_rng(key);m=p.mean(0);flip=np.array([-1 if key%2 else 1,1]);q=(p-m)*flip+m
 if not key%2:q=q[:,::-1]
 # Deliberately displace all centers, both by a smooth nonrigid field and by independent noise.
 err=.057*np.c_[np.sin(1.7*q[:,1]+.3),np.cos(1.4*q[:,0]-.9)]+rng.uniform(-.041,.041,q.shape)
 q=(q+err)[rng.permutation(len(q))]
 path=Path(f'blind_{key}.csv');np.savetxt(path,q,delimiter=',',header='x,y',comments='',fmt='%.12f')
 return dict(seed=key,rms_center_motion=float(np.mean(np.sum(err**2,1))**.5),max_center_motion=float(np.linalg.norm(err,axis=1).max()),hash=hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':print([make(sys.argv[1],int(k)) for k in sys.argv[2:]])
