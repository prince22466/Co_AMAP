from screen import *
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import warnings
def loads(q):
 n=len(q);K=2*n;ij=cKDTree(q[:,:2]).query_pairs(1.64,output_type='ndarray');i,j=ij.T;U,g=allsep(q,i,j);k=len(i);idx=g.argmax(1);u=U[np.arange(k),idx];h=((q[i,:2]-q[j,:2])*u).sum(1)-g[np.arange(k),idx];r=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*K).repeat(2)]
 c=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 v=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],K),np.full(2*K,-.5)].ravel()];p=q[:,:2].ravel();A=coo_matrix((v,(r,c)),shape=(k+2*K,K+1)).tocsc()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(np.r_[np.zeros(K),1.],A_ub=A,b_ub=np.r_[-h,-np.tile(np.repeat(half(q[:,2]),2),2)],bounds=[*zip(p-.04,p+.04),(0,length(q)+.3)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 assert res.success;w=-res.ineqlin.marginals[:k];return {tuple(key):float(x) for key,x in zip(ij,w)}
def main(src,out):
 inv=json.loads((out/'inventory.json').read_text());available=[r for r in inv if r['separated_options']];available.sort(key=lambda r:r['options'][0][0],reverse=True);ss=[]
 # Finite prospect selection: strongest eight two-location witness from pure geometry.
 D=read(src,[r['n'] for r in available[:8]])
 for r in available[:8]:
  p=align(D[r['n']]);p[:,:2]-=length(p)/2;du=loads(p);ps=r['pairs'];opts=[]
  for e in ps:e['dual']=du.get(tuple(sorted(e['ij'])),0.)
  for a,e in enumerate(ps):
   for b,f in enumerate(ps[:a]):
    ds=np.linalg.norm(np.array(e['centroid'])-f['centroid'])
    if len(set(e['ij']+f['ij']))<4 or ds<3.5 or min(e['dual'],f['dual'])<1e-6:continue
    opts.append((min(e['dual']*e['exact_gain'],f['dual']*f['exact_gain']),float(ds),a,b))
  opts.sort(reverse=True);ss.append(dict(n=r['n'],sparse_pairs=len(ps),loaded_count=sum(e['dual']>1e-6 for e in ps),loaded_separated=len(opts),top=opts[:8],pairs=ps))
 best=max(ss,key=lambda r:r['top'][0][0] if r['top'] else 0);print([(r['n'],r['loaded_count'],r['loaded_separated'],r['top'][0] if r['top'] else None) for r in ss]);(out/'selection.json').write_text(json.dumps(dict(selected=best['n'],screen=ss),indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
