"""34 pair local upper certificate, even after deleting both center transfer roles."""
from .run import X,live,target,phi,terms,ax,ii,OPTS,sha,root,np,json,linprog,process_time,tick
from decimal import Decimal as D, localcontext
import sys
PAIRS=[(0, 10), (3, 13), (10, 19), (13, 20), (19, 20), (20, 23), (20, 28), (23, 31), (24, 33), (31, 40), (32, 33), (32, 40), (33, 42), (40, 49), (42, 43), (43, 52), (52, 113), (52, 201), (63, 73), (73, 80), (80, 83), (80, 88), (83, 91), (84, 93), (91, 100), (92, 93), (92, 100), (93, 102), (100, 109), (102, 103), (103, 113), (113, 201), (195, 201), (201, 202)]

RADIUS=18  # hundredths
TEST='0.93503'
SCL=10**9
def prepare():
 with localcontext() as ctx:
  ctx.prec=55
  # The physical stem angles are +/-phi and the 11 anchor posts are upright.
  # Taylor remainder for <.7 radians after 30 terms is < 1 / 59!.
  z=D('0.698336838403886')
  assert abs(float(z)-phi)<1.e-14
  c=x=D(1);s=y=z
  for k in range(1,30):
    x*=-z*z/(2*k*(2*k-1));y*=-z*z/(2*k*(2*k+1))
    c+=x;s+=y
  labels=sorted({i for g in PAIRS for i in g})
  active=[i for i in labels if live[i]]
  assert 59 not in labels and 121 not in labels
  n=2*len(active)
  def axis(i):
    if ax[i]:return (D(1),D(0))
    return (c,s if X[i,2]>0 else -s)
  def rot(v):return (-v[1],v[0])
  def dot(v,w):return v[0]*w[0]+v[1]*w[1]
  def support(i,v):
    a=axis(i);d=D(TEST) if i==target else D(1)
    return (abs(dot(v,a))+abs(dot(v,rot(a))))*d/2
  B=[];w=[];groups=[]
  for i,j in PAIRS:
    d=[D(str(float(X[j,h])))-D(str(float(X[i,h])))for h in range(2)]
    rows=[]
    for v in sorted(set([axis(i),axis(j)])):
      for _ in range(4):
        v=rot(v)
        line=[0]*n
        for label,sign in ((i,1),(j,-1)):
          if label not in active:continue
          k=2*active.index(label)
          line[k:k+2]=[sign*round(g*SCL) for g in v]
        rhs=round((dot(v,d)-support(i,v)-support(j,v))*SCL)+20
        # Coefficients rounded, then relax rhs by 20 nanounits.
        # Max coefficient error times motion <= 4*.5*.18 nanounits.
        if 100*rhs>=-RADIUS*sum(map(abs,line)):
          rows.append(len(B));B.append(line);w.append(rhs)
    assert rows
    groups.append(rows)
  return np.array(B),np.array(w),PAIRS,groups
def guide():
 a=terms(X,False)
 z=a['lp'](a["d"])
 use=a["rr"][a["d"][-z.ineqlin.marginals>1.e-9]]
 return list(zip(a["i"][use],a["j"][use]))
def prove(maxn=1024,save=None):
 B,w,pairs,groups=prepare()
 rows=[g[0]for g in groups if len(g)==1]
 opts=[k for k,g in enumerate(groups) if len(g)>1]
 A=np.c_[B/SCL,-np.ones(len(B))]
 b=w/SCL
 N=B.shape[1];r=RADIUS/100.
 objective=np.r_[np.zeros(N),1.]
 priority=guide()
 priority.sort()
 NN=0;min_gap=1.;leaves=0
 def rec(rows,branch):
  nonlocal NN,min_gap,leaves
  NN+=1
  if NN>maxn:raise RuntimeError('cap')
  z=linprog(objective,A_ub=A[rows],b_ub=b[rows],bounds=[(-r,r)]*N+[(None,None)],method='highs',options=OPTS)
  assert z.success
  if z.fun>1.e-9:
   use=np.rint(-z.ineqlin.marginals*1.e10).astype(np.int64)
   W={k:int(y)for k,y in zip(rows,use)if y}
   assert all(y>0 for y in W.values())
   vector=np.array(list(W.values()),dtype=object)
   weights=vector@B[list(W)].astype(object)
   gap=-100*int(vector@w[list(W)].astype(object))-RADIUS*sum(map(abs,weights))
   assert gap>0,(z.fun,gap)
   min_gap=min(min_gap,gap/(100.*SCL*sum(W.values())))
   leaves+=1
   return list(W.items())
  violation=A[:,:N]@z.x[:-1]-b
  bad=[(min(violation[groups[i]]),i) for i in opts if min(violation[groups[i]])>1.e-9]
  assert bad,('possible',z.fun)
  _,i=max(bad,key=lambda r:(pairs[r[1]]in priority,r[0]))
  return [i,[rec(rows+[v],branch+[v]) for v in groups[i]]]
 tree=rec(rows,[])
 if save is not None:save.write_text(json.dumps(tree,separators=(',',':'))+'\n')
 return NN,leaves,min_gap,len(rows),len(opts)
def verify(path):
 B,w,pairs,groups=prepare()
 B=B.astype(object);w=w.astype(object)
 rows=[g[0]for g in groups if len(g)==1]
 opts=[k for k,g in enumerate(groups) if len(g)>1]
 ns=0;leaves=0;min_gap=1.
 def walk(rows,tree):
    nonlocal ns,leaves,min_gap
    ns+=1
    if isinstance(tree[0],int):
      i,children=tree
      assert i in opts and len(children)==len(groups[i])
      for row,node in zip(groups[i],children):walk(rows+[row],node)
    else:
      inds=[i for i,u in tree]
      assert set(inds).issubset(rows)
      assert all(type(u)==int and u>0 for i,u in tree)
      a=np.array([u for i,u in tree],dtype=object)
      # Weighted inequalities say b >= y.d; independent xy motion gives
      # y.d >= -.18*norm1(y). A strict contradiction certifies this leaf.
      gap=-100*(a@w[inds])-RADIUS*sum(map(abs,a@B[inds]))
      assert type(gap)==int and gap>0
      min_gap=min(min_gap,gap/(100.*SCL*sum(a)))
      leaves+=1
 walk(rows,json.loads(path.read_text()))
 labels=sorted({k for g in pairs for k in g})
 print('upper strict',TEST,'nodes',ns,'leaves',leaves,'min guarded residual',min_gap,
    'fixed',sorted(i for i in labels if not live[i]),'live',sorted(i for i in labels if live[i]))
 print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':
 path=root/'proof.json'
 if '--generate' in sys.argv:prove(save=path)
 verify(path)

