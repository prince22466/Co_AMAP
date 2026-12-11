"""Blocker graph of 101-square layout; select one 5-row release, solve exactly against matched random."""
from generator import *
from functools import lru_cache
def setup():
 angle,phase=cases2['left15'];rows=bankfan(0,angle[0],phase[0],'deep')+bankfan(1,angle[1],phase[1],'deep');keys=[(r[0],r[1]) for r in rows];M=len(rows)
 slots=[];pall=[];oid=[];at=[];d0=[]
 for r,(_,_,opts,meta) in enumerate(rows):
  ids=[]
  for p in opts:
   ix=len(oid);ids.append(ix);a=len(pall);oid.append(np.arange(a,a+len(p)));pall.extend(p);at.extend([ix]*len(p));d0.extend(range(len(p)))
  slots.append(ids)
 N=len(oid);lens=np.array([len(ix) for ix in oid]);pall=np.array(pall);at=np.array(at);d0=np.array(d0);maxlen=max(lens)
 cap=np.broadcast_to(lens[:,None,None],(N,N,maxlen+1)).astype(np.int16).copy();i,j=cKDTree(pall[:,:2]).query_pairs(1.415,output_type='ndarray').T;bad=margin(pall[i],pall[j])<EPS;i,j=i[bad],j[bad]
 for ii,jj in [(i,j),(j,i)]:np.minimum.at(cap,(at[ii],at[jj],d0[jj]+1),d0[ii])
 cap=np.minimum.accumulate(cap,axis=-1);rec=json.load(open('start_rows.json'));choice=np.array([s[0] for s in slots]);K=np.zeros(M,int)
 for c in rec['row_choices']:
  r=keys.index((c['bank'],c['row']));choice[r]=slots[r][c['phase_index']];K[r]=c['count']
 return rows,keys,M,slots,pall,oid,lens,cap,choice,K
def pick(G):
 rows,keys,M,slots,p,oid,lens,cap,choice,K=G
 # For an ambitious single train state's threshold k, each incumbent colliding with it must relinquish its old state.
 # Retain exact necessary blocker closures of width 3..5. For release of fewer than 5 rows, pad with linked
 # blockers from other improving states. Every scored set is connected in the union of directed blocker-star edges.
 stars={};edge=[set() for _ in range(M)];raw=0
 for r in range(M):
  ot=np.array([h for h in range(M) if h!=r and K[h]]);cnt=K[r]
  for o in slots[r]:
   vals=cap[o,choice[ot],K[ot]]
   for k in range(cnt+1,lens[o]+1):
    blocked=ot[vals<k];S=tuple(sorted([r,*map(int,blocked)]))
    if len(S)>5:continue
    for h in blocked:edge[r].add(int(h));edge[h].add(r)
    if len(S)<2:continue
    raw+=1;stars.setdefault(S,[]).append((r,o,k))
 cand=set()
 def gen(S):
  if len(S)==5:cand.add(tuple(sorted(S)));return
  for h in set.union(*(edge[i] for i in S))-set(S):gen(S|{h})
 for S in stars:gen(set(S))
 def stats(S):
  others=np.array([r for r in range(M) if r not in S and K[r]]);ml={}
  for r in S:
   ml[r]=cap[np.array(slots[r])[:,None],choice[others],K[others]].min(1)
  gains={r:max(ml[r])-K[r] for r in S};ub=sum(gains.values());return others,ml,gains,int(ub)
 def rank(S):
  if sum(K[i]>=4 for i in S)<2 or len(set(keys[i][0] for i in S))!=2:return (-1e6,)
  oth,ml,gain,ub=stats(S)
  # Highest feasible single change after a proposed star, accounting for best possible repairs of its blockers.
  potential=[]
  for r in S:
   ix=np.array(slots[r])
   for t in range(len(ix)):
    o=ix[t]
    for k in range(int(K[r])+1,int(ml[r][t])+1):
     missing=[s for s in S if s!=r and cap[o,choice[s],K[s]]<k]
     if not missing:continue
     repair=[int(np.max(np.minimum(ml[s],cap[np.array(slots[s]),o,k])))-K[s] for s in S if s!=r]
     potential.append(k-K[r]+sum(repair))
  return (max(potential,default=-100),sum(z>=1 for z in potential),sum(z>=2 for z in potential),ub,sum(K[i] for i in S))
 # Cheap upper cull; ranking is not a full feasibility solve or full geometry evaluation.
 eligible=[(stats(S)[3],S) for S in cand if sum(K[i]>=4 for i in S)>=2 and len(set(keys[i][0] for i in S))==2]
 eligible.sort(key=lambda t:(-t[0],t[1]));pool=eligible[:160];rated=sorted([(rank(S),S) for ub,S in pool],key=lambda t:(tuple(-v for v in t[0]),t[1]));score,S=rated[0]
 # Random arm matched to number of changed row groups, per-bank composition and number of starting long rows;
 # draw uniformly from that stratum of ordinary 5-row groups, independent of blocker leverage.
 def typ(s):return (sum(keys[i][0]==0 for i in s),sum(K[i]>=4 for i in s))
 eligible_random=[ss for ss in sorted(cand) if ss!=S and typ(ss)==typ(S) and sum(K[i]>0 for i in ss)==sum(K[i]>0 for i in S)]
 popgap=min(abs(sum(K[i] for i in ss)-sum(K[i] for i in S)) for ss in eligible_random)
 other=[ss for ss in eligible_random if abs(sum(K[i] for i in ss)-sum(K[i] for i in S))==popgap];rng=np.random.default_rng(14033);R=other[int(rng.integers(len(other)))]
 return S,R,dict(raw_improving_templates=raw,unique_blocker_stars=len(stars),connected_candidate_groups=len(cand),eligible_groups=len(eligible),ranked_groups=len(pool),target_rank=list(map(int,score)),random_stratum=len(other),target=list(S),random=list(R),target_examples=[{'row':int(r),'option':int(o),'length':int(k),'must_change':list(map(int,group))} for group,ideas in stars.items() if set(group)<=set(S) for r,o,k in ideas[:1]][:10])
def optimize(G,S):
 rows,keys,M,slots,p,oid,lens,cap,choice,K=G;S=tuple(S);outside=np.array([r for r in range(M) if r not in S and K[r]],dtype=int);fixed=int(K[outside].sum());states=[]
 for r in S:
  d=[(int(slots[r][0]),0)];oo=np.array(slots[r]);maxlen=cap[oo[:,None],choice[outside],K[outside]].min(1) if len(outside) else lens[oo]
  for o,k in zip(oo,maxlen):d.extend((int(o),n) for n in range(1,int(k)+1))
  d.sort(key=lambda z:-z[1]);states.append(d)
 # Precompute exact bit masks of compatible alternatives for other released rows. No connectivity restrictions here:
 # a maximum without these is still a valid upper over our connected two-bank family.
 masks=[];full=[(1<<len(z))-1 for z in states];levels=[]
 for u,z in enumerate(states):
  ix=np.array(z);lev=[sum((1<<i) for i,(o,t) in enumerate(z) if t>=k) for k in range(1+max(t for o,t in z))];levels.append(lev)
  block=[]
  for v,w in enumerate(states):
   if v==u:block.append([]);continue
   jx=np.array(w);ok=cap[ix[:,0,None],jx[None,:,0],jx[None,:,1]]>=ix[:,1,None]
   block.append([int.from_bytes(b,'little') for b in np.packbits(ok,axis=1,bitorder='little')])
  masks.append(block)
 def maxv(i,m):return states[i][(m&-m).bit_length()-1][1] if m else -10000
 best=int(sum(K[list(S)]));record=None;nodes=0
 def dfs(free,D,cnt,sel):
  nonlocal nodes,best,record
  nodes+=1
  if not free:
   if cnt>best:best=cnt;record=sel.copy()
   return
  mx={i:maxv(i,D[i]) for i in free};tot=sum(mx.values())
  if cnt+tot<=best:return
  # Apply the feasible-minimum-length implied by the incumbent to decide branching order.
  available={}
  for i in free:
   k=max(0,best+1-cnt-(tot-mx[i]))
   if k>=len(levels[i]):return
   mask=D[i]&levels[i][k]
   if not mask:return
   available[i]=mask
  i=min(free,key=lambda i:(available[i].bit_count(),-mx[i]));others=tuple(q for q in free if q!=i);bits=available[i]
  while bits:
   x=bits&-bits;x=x.bit_length()-1;bits&=bits-1;v=states[i][x][1]
   if cnt+v+tot-mx[i]<=best:break
   DD=D.copy()
   for j in others:DD[j]&=masks[i][j][x]
   if all(DD[j] for j in others):
    sel[i]=x;dfs(others,DD,cnt+v,sel);del sel[i]
 dfs(tuple(range(len(S))),full[:],0,{})
 cc=choice.copy();kk=K.copy()
 if record:
  for i,x in record.items():cc[S[i]],kk[S[i]]=states[i][x]
 w=np.vstack([p[oid[cc[r]][:kk[r]]] for r in range(M) if kk[r]])
 ck=checks(w);assert all(t['reason']=='ok' for t in ck.values()) and len(w)==best+fixed
 out=dict(groups=list(map(int,S)),row_keys=[keys[r] for r in S],fixed_count=fixed,nodes=nodes,states=[len(a) for a in states],initial=int(K.sum()),maximum=best+fixed,start_counts=K[list(S)].tolist(),final_counts=kk[list(S)].tolist(),v20=ck,details=[dict(r=int(r),start=rows[r][3][slots[r].index(choice[r])],end=rows[r][3][slots[r].index(cc[r])]) for r in S])
 return out,w
def main():
 G=setup();S,R,z=pick(G);print('picked',S,R,z['target_rank'],flush=True)
 for nm,G0 in [('target',S),('random',R)]:
  r,w=optimize(G,G0);np.savetxt(nm+'.csv',w,delimiter=',',fmt='%.16g');z[nm+'_run']=r;print(nm,r['maximum'],r['nodes'],r['start_counts'],r['final_counts'],flush=True)
 Path('receipt.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':main()
