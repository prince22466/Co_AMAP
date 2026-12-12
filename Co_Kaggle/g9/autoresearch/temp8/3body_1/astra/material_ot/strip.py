from ot import *
import json,sys
def main():
 truth=np.array([[.84,.93,.22],[2.30,1.08,-.36]]);x0=np.array([[.76,.92,.16],[.88,.97,-.12]]);L=3.10;cases=[]
 for seed in range(3):
  for inj in [False,True]:
   # The two known target patches supply *unlabeled shuffled points* only.
   # Simulated measurement quadrature and source phases differ.
   q=x0.copy();h=[]
   for phase,k in enumerate([3,4,5,6]):
    local,_=sample(k,L,phase,seed+111,.72);bedp,_=sample(k,L,phase,seed+711,.72);bed=rigid(truth,bedp).reshape(-1,2);rng=np.random.default_rng(seed+phase);rng.shuffle(bed)
    for it in range(12):
     ss=rigid(q,local);z=ss.reshape(-1,2);D=cdist(z,bed,'sqeuclidean')
     if inj:_,j=linear_sum_assignment(D)
     else:j=D.argmin(1)
     qa=align(bed[j].reshape(ss.shape),local,L);q[:,:2]+=.80*(qa[:,:2]-q[:,:2]);q[:,2]+=.8*((qa[:,2]-q[:,2]+np.pi)%(2*np.pi)-np.pi)
    h.append(dict(k=k,proposed=len(j),unique=len(np.unique(j))))
   I,J=linear_sum_assignment(cdist(q[:,:2],truth[:,:2]));err=np.sqrt(np.mean(np.sum((q[I,:2]-truth[J,:2])**2,axis=1)));angle=np.sqrt(np.mean(((q[I,2]-truth[J,2]+np.pi/4)%(np.pi/2)-np.pi/4)**2));z=sat(q)
   cases.append(dict(seed=seed,inject=inj,center_rms=err,bearing_rms=float(angle),max_pen=z[0],history=h));np.savetxt(f'strip{seed}_{int(inj)}.csv',q,delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
 print(cases);Path('strip.json').write_text(json.dumps(cases,indent=2))
if __name__=='__main__':main()
