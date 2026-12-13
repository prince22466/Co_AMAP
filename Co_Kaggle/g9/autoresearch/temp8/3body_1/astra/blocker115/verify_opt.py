"""Independent meet-in-the-middle count: direct separating-face tests, no cached prefix-depth solver or DFS."""
from generator import *
from dataclasses import dataclass
def overlap(P,Q):
 if not len(P) or not len(Q):return False
 # Full four-face pair separation via individual square-plane supports, independent of prefix-depth caching.
 d=P[:,None,:2]-Q[None,:,:2];a,b=np.broadcast_arrays(P[:,None,2],Q[None,:,2]);theta=np.stack([a,a+np.pi/2,b,b+np.pi/2],axis=2);zx=np.cos(theta);zy=np.sin(theta);xx=np.abs(d[:,:,0,None]*zx+d[:,:,1,None]*zy)
 def support(t):return .5*(np.abs(np.cos(t))+np.abs(np.sin(t)))
 s=xx-support(a[:,:,None]-theta)-support(b[:,:,None]-theta)
 return bool(np.any(np.max(s,2)<EPS))
def states_for(S):
 angles,p=cases2['left15'];rows=bankfan(0,angles[0],p[0],'deep')+bankfan(1,angles[1],p[1],'deep');keys=[(r[0],r[1]) for r in rows];rec=json.load(open('start_rows.json'));occupied=[];m=[0]*len(rows)
 for c in rec['row_choices']:
  i=keys.index((c['bank'],c['row']));m[i]=c['count']
  if i not in S:occupied.append(rows[i][2][c['phase_index']][:c['count']])
 fixed=np.vstack(occupied);states=[]
 for i in S:
  v=[np.zeros((0,3))]
  for p in rows[i][2]:
   for k in range(1,len(p)+1):
    if overlap(p[k-1:k],fixed):break
    v.append(p[:k,:])
  states.append(v)
 return len(fixed),states
def mitm(fixed,ss,initial):
 # Given all geometrically legal row prefixes vs fixed poses, split released variables into a matched pair and a triple.
 # Enumerate pair states sorted by descending count, and use integer masks to find the best pair for every compatible triple.
 ix=sorted(range(len(ss)),key=lambda i:-len(ss[i]))
 A=[ss[i] for i in ix];N=len(A);D={}
 for i in range(N):
  for j in range(i+1,N):D[i,j]=np.array([[not overlap(p,q) for q in A[j]] for p in A[i]])
 V=[np.array([len(p) for p in v]) for v in A];combo=list(zip(*np.where(D[0,1])));combo.sort(key=lambda t:-(V[0][t[0]]+V[1][t[1]]));pi,pj=np.array(combo).T;score=V[0][pi]+V[1][pj];nr=len(score)
 masks=[]
 for i in range(2,N):
  bits=(D[0,i][pi,:]&D[1,i][pj,:]).T;masks.append([int.from_bytes(row,'little') for row in np.packbits(bits,axis=1,bitorder='little')])
 maxc=-1;valid=0;arg=[]
 cond=np.full(N,-1,int)
 grow_masks=[int.from_bytes(np.packbits(V[i][[pi,pj][i]]>initial[ix[i]],bitorder='little'),'little') for i in [0,1]]
 minima=[int(initial[ix[i]]) for i in range(N)]
 for t in itertools.product(*[range(len(g)) for g in A[2:]]):
  if any(not D[i,j][t[i-2],t[j-2]] for i in range(2,N) for j in range(i+1,N)):continue
  avail=(1<<nr)-1
  for i,s in enumerate(t):avail &= masks[i][s]
  if not avail:continue
  bit=((avail&-avail).bit_length()-1);v=int(score[bit])+sum(len(A[i+2][s]) for i,s in enumerate(t));valid+=1
  for d in [0,1]:
   can=avail&grow_masks[d]
   if can:
    adj=((can&-can).bit_length()-1);cond[d]=max(cond[d],v-int(score[bit])+int(score[adj]))
  for d in range(2,N):
   if len(A[d][t[d-2]])>minima[d]:cond[d]=max(cond[d],v)
  if v>maxc:maxc=v;arg=[A[0][pi[bit]],A[1][pj[bit]],*[A[i+2][s] for i,s in enumerate(t)]]
 return dict(row_states=[len(v) for v in ss],enumerated_pair_configs=len(combo),compatible_other_configs=valid,maximum=fixed+maxc,forced_growth_ceiling=[fixed+int(cond[ix.index(i)]) if cond[ix.index(i)]>=0 else None for i in range(N)]),arg
def toy():
 step=1.13
 A=np.array([[.57,.58,0.],[.57+step,.58,0.]])
 B=[np.array([[.57+step,.58,np.deg2rad(3.)]]),np.array([[.57+2*step,.59,np.deg2rad(-2.)]])]
 C=[np.array([[.57+2*step,.59,np.deg2rad(1.)]]),np.array([[.57+3*step,.59,np.deg2rad(4.)]])]
 E=np.zeros((0,3));start=[A[:1],B[0],C[0]];states=[[E,A[:1],A], [E,*B], [E,*C]];out={}
 for k in range(4):
  for subset in itertools.combinations(range(3),k):
   frozen=[start[i] for i in range(3) if i not in subset]
   best=-1;save=None
   for tup in itertools.product(*(states[i] for i in subset)):
    allv=frozen+list(tup)
    if any(overlap(x,y) for x,y in itertools.combinations(allv,2)):continue
    cover=np.vstack([q for q in allv if len(q)]) if any(len(q) for q in allv) else E
    if len(cover)>best:best=len(cover);save=cover
   out[str(subset)]={'count':best,'v20':checks(save)}
   if k==3:np.savetxt('toy.csv',save,delimiter=',',fmt='%.16g')
   if best!=(4 if k==3 else 3):raise ValueError((subset,best))
 # Send the fixture through the actual production branch-and-bound, not just the independent brute-force oracle.
 from search import optimize
 groups=[[A],B,C];slots=[];oid=[];allpoints=[];optid=[];dep=[]
 for g in groups:
  ids=[]
  for p in g:
   idx=len(oid);ids.append(idx);oid.append(np.arange(len(allpoints),len(allpoints)+len(p)));allpoints.extend(p);optid.extend([idx]*len(p));dep.extend(range(len(p)))
  slots.append(ids)
 pp=np.array(allpoints);N=len(oid);lens=np.array([len(v) for v in oid]);cap=np.broadcast_to(lens[:,None,None],(N,N,int(lens.max())+1)).copy()
 for i,j in itertools.combinations(range(len(pp)),2):
  if not overlap(pp[i:i+1],pp[j:j+1]):continue
  for u,v in [(i,j),(j,i)]:cap[optid[u],optid[v],dep[v]+1]=min(cap[optid[u],optid[v],dep[v]+1],dep[u])
 cap=np.minimum.accumulate(cap,axis=-1);rows=[(0,i,o,list(range(len(o)))) for i,o in enumerate(groups)];G=(rows,[(0,i) for i in range(3)],3,slots,pp,oid,lens,cap,np.array([s[0] for s in slots]),np.ones(3,int))
 for k in range(1,4):
  for S in itertools.combinations(range(3),k):
   rr,ww=optimize(G,S)
   if rr['maximum']!=out[str(S)]['count']:raise ValueError((S,rr))
   out[str(S)]['production_max']=rr['maximum']
 Path('toy.json').write_text(json.dumps(out,indent=2));return out
def main():
 toy();src=json.load(open('receipt.json'));result={}
 for name in ['target','random']:
  fixed,states=states_for(src[name]);r,arg=mitm(fixed,states,src[name+'_run']['start_counts']);result[name]=r;print(name,r,flush=True)
  if r['maximum']!=src[name+'_run']['maximum']:raise ValueError(r)
 Path('independent.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
