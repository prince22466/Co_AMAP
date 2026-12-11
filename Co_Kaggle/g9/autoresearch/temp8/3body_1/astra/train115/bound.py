"""Upper certificate over all continuous endpoint phases in [0,pitch] of the *same* trains."""
from trains import *
from scipy.sparse.csgraph import maximum_bipartite_matching
def thresholds(a,L,b,sigma,phasebin=(0.,1.)):
 e=np.array([np.cos(a),np.sin(a)]);f=np.array([-np.sin(a),np.cos(a)]);rows=bank(a,L,b,sigma,[0]);out=[]
 for _,j,opts in rows:
  p=opts[0];mid=np.array([L/2,L/2])+(j+sigma)*PITCH*f;h=half(a)+EPS;span=[]
  for d in [0,1]:
   if abs(e[d])>1e-10:span.append(sorted([(h-mid[d])/e[d],(L-h-mid[d])/e[d]]))
  avail=min(z[1] for z in span)-max(z[0] for z in span);u=e*(1-2*b);r=.00035
  for k in range(1,len(p)+1):
   smin=phasebin[0]*PITCH;smax=min(PITCH*phasebin[1],max(0.,avail-(k-1)*PITCH))
   lo=smax-.5;hi=(k-1)*PITCH+.5+smin
   lng=max(0.,hi-lo) if smax+1e-10>=smin else -100.;c=p[0,:2]+u*(lo+hi)/2
   out.append((j,k,c,e,f,lng/2-r,.5-r))
 return out
def clash(A,B):
 _,_,a,e,f,x,y=A;_,_,b,g,h,z,w=B
 if min(x,y,z,w)<=0:return -1
 return min((x*abs(e@u)+y*abs(f@u)+z*abs(g@u)+w*abs(h@u)-abs((b-a)@u)) for u in [e,f,g,h])
def upper(key):
 a,b,pa,pb=cases[key];L=10.98;A=thresholds(np.deg2rad(a),L,0,pa);B=thresholds(np.deg2rad(b),L,1,pb)
 G=np.array([[clash(x,y)>1e-8 for y in B] for x in A]);mat=maximum_bipartite_matching(sparse.csr_matrix(G),perm_type='column')
 match=[[int(i),int(j)] for i,j in enumerate(mat) if j>=0];ub=len(A)+len(B)-len(match);maxk=max(v[1] for v in A+B)
 assert (4*maxk*(PITCH-1))<np.pi*.00035
 z=dict(profile=key,bank_slots=[len(A),len(B)],matched=len(match),upper=ub,match=match,min_margin=min(clash(A[i],B[j]) for i,j in match),max_train=maxk,proxy_inset=.00035)
 return z
if __name__=='__main__':
 out={k:upper(k) for k in cases};Path('continuous_bound.json').write_text(json.dumps(out,indent=2));print({k:v['upper'] for k,v in out.items()},flush=True)
