from screen import *
def matched(p,q):
 x=align(p);x[:,:2]-=length(p)/2;y=align(q);y[:,:2]-=length(q)/2;best=None
 for f in [1,-1]:
  for t in range(4):
   z=y.copy();z[:,0]*=f;z[:,2]=np.arctan2(np.sin(z[:,2]),f*np.cos(z[:,2]))
   for _ in range(t):z[:,:2]=z[:,[1,0]]*[-1,1];z[:,2]+=np.pi/2
   dd=cdist(x[:,:2],z[:,:2]);i,j=linear_sum_assignment(dd);dist=dd[i,j];rms=float((dist**2).mean()**.5)
   if best is None or rms<best[0]:best=rms,z[j]
 return align(x),align(best[1]),best[0]
def gaps(p,ij,u):
 a=p[ij[:,0],2];b=p[ij[:,1],2];d=p[ij[:,0],:2]-p[ij[:,1],:2];rada=lambda x:.5*(abs(np.cos(x)*u[:,0]+np.sin(x)*u[:,1])+abs(-np.sin(x)*u[:,0]+np.cos(x)*u[:,1]))
 return (u*d).sum(1)-rada(a)-rada(b)
def main(src,out):
 p=read(src/'s13.csv',[199])[199];q=read(out/'seed_199_s6.csv',[199])[199];p,q,rms=matched(p,q);m=Model(p,.36);ij=m.ij;u0=m.U;u1,_=separating_axes(q,*ij.T);diag=np.stack([gaps(p,ij,u0),gaps(q,ij,u0),gaps(p,ij,u1),gaps(q,ij,u1)],axis=1);eps=2e-8
 viableA=diag[:,1]>=-eps;viableB=diag[:,2]>=-eps;useB=(~viableA)&viableB;flex=(~viableA)&(~viableB);ii=ij[flex];drop=set(map(tuple,ii.tolist()));ov={tuple(i):u for i,u in zip(ij[useB],u1[useB])};M=build(p,.36,ov)
 rc=optimize(M,drop);fullA=optimize(build(p,.36));fullB=optimize(build(q,.36));std=dict(side=length(p),warm_side=length(q),rms=rms,total_qualified_pairs=len(ij),common_S13=int(viableA.sum()),common_S6=int(useB.sum()),discordant=len(ii),center_largest_move=float(np.linalg.norm(p[:,:2]-q[:,:2],axis=1).max()),threshold=length(p)-.0001,common_floor=rc['exact_lower'],floating_LP=rc['float_relax_L'],fixed_A=fullA['exact_lower'],fixed_B=fullB['exact_lower'],eps=eps)
 np.savez(out/'bridge.npz',p=p,q=q,ij=ij,u0=u0,u1=u1,useB=useB,flex=flex);(out/'common_certificate.json').write_text(json.dumps(rc));(out/'bridge.json').write_text(json.dumps(std,indent=2));print(std)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
