import sys,numpy as np,subprocess
j,k=sys.argv[1:];a,b='loop'+j,'loop'+k;name='pair'+j+k;ps=[]
for src,other in [(a,b),(b,a)]:
 subprocess.run(['./c',src,'pool','.075','32',other],check=True,stdout=subprocess.DEVNULL);ps.append(np.loadtxt(src+'_q.txt',ndmin=2))
p=np.unique(np.r_[ps[0],ps[1]],axis=0);D=p[:,:2];c=np.cos(p[:,2]);s=np.sin(p[:,2]);np.savetxt(name+'_q.txt',p,fmt='%.17g');np.savetxt(name+'.txt',np.r_[np.loadtxt(a+'.txt'),np.loadtxt(b+'.txt')],fmt=['%.17g','%.17g','%d']);
with open(name+'_conf.txt','w') as f:
 for i in range(len(p)):
  x,y=(D[:i]-D[i]).T;r=.5*(1+abs(c[i]*c[:i]+s[i]*s[:i])+abs(c[i]*s[:i]-s[i]*c[:i]));m=np.maximum.reduce([abs(c[i]*x+s[i]*y),abs(c[i]*y-s[i]*x),abs(c[:i]*x+s[:i]*y),abs(c[:i]*y-s[:i]*x)])-r
  for z in np.flatnonzero(m<1e-10):f.write(f'{z} {i}\n')
