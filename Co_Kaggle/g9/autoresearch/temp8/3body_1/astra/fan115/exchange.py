"""Populate the preflight-approved pool from the same existing legal fixed-rail start; exact two-row exchanges."""
from fan import *
def exchange(mode):
 angle,phase=cases2['left15'];rows=bankfan(0,angle[0],phase[0],mode)+bankfan(1,angle[1],phase[1],mode);keys=[(r[0],r[1]) for r in rows];M=len(rows)
 slots=[];pall=[];oid=[];at=[];d0=[]
 for r,(_,_,opts,meta) in enumerate(rows):
  ids=[]
  for p in opts:
   ix=len(oid);ids.append(ix);a=len(pall);oid.append(np.arange(a,a+len(p)));pall.extend(p);at.extend([ix]*len(p));d0.extend(range(len(p)))
  slots.append(ids)
 N=len(oid);lens=np.array([len(ix) for ix in oid]);pall=np.array(pall);at=np.array(at);d0=np.array(d0);maxlen=max(lens)
 # allowed[source option, other option, other occupied length] = longest source prefix before first collision.
 cap=np.broadcast_to(lens[:,None,None],(N,N,maxlen+1)).astype(np.int16).copy();i,j=cKDTree(pall[:,:2]).query_pairs(1.415,output_type='ndarray').T;bad=margin(pall[i],pall[j])<EPS;i,j=i[bad],j[bad]
 for ii,jj in [(i,j),(j,i)]:np.minimum.at(cap,(at[ii],at[jj],d0[jj]+1),d0[ii])
 cap=np.minimum.accumulate(cap,axis=-1);rec=json.load(open('left15.json'))['fixed'];choice=np.array([s[0] for s in slots]);K=np.zeros(M,int)
 for c in rec['row_choices']:
  r=keys.index((c['bank'],c['row']));choice[r]=slots[r][c['phase_index']];K[r]=c['count']
 init=K.sum();rng=np.random.default_rng(2160);best=(int(init),choice.copy(),K.copy());seen=set();trace=[]
 def valid(choice,K):
  for bank0 in (0,1):
   rr=[r for r,z in enumerate(rows) if z[0]==bank0 and K[r]]
   if (np.max(rr)-np.min(rr)+1)!=len(rr) or K[rr].sum()<16:return False
   for r,s in zip(rr,rr[1:]):
    i,j=choice[r],choice[s];a=pall[oid[i][:K[r]]];b=pall[oid[j][:K[s]]];e=np.array([np.cos(a[0,2]),np.sin(a[0,2])])*(1-2*bank0)
    # Match the original selection model's projected train-overlap connectivity rule.
    u=a[:,:2]@e;v=b[:,:2]@e
    if max(u[0],v[0])-min(u[-1],v[-1])>=.98:return False
  return True
 def change(c,k):
  return sum(1 for r in range(M) if k[r] and any(abs(v)>1e-8 for v in rows[r][3][slots[r].index(c[r])][:2]))
 bestvar=0
 pairs=list(itertools.combinations(range(M),2))
 # Exact two-row population ceiling around the original legal seed, ignoring connectivity and per-bank minima
 # (therefore also upper-bounds our connected model). No sampling or tie-break limits in this specific audit.
 hist={}; absbest=(int(init),choice.copy(),K.copy());long_single=[0,0]
 for r in range(M):
  ot=np.array([i for i in range(M) if i!=r and K[i]]);ii=np.array(slots[r]);la=cap[ii[:,None],choice[ot],K[ot]].min(1)
  if K[r]>=4:
   long_single[0]+=1
   if any(l>=K[r] and any(abs(v)>1.e-7 for v in rows[r][3][t][:2]) for t,l in enumerate(la)):long_single[1]+=1
 for r,s in pairs:
  ot=np.array([i for i in range(M) if i not in (r,s) and K[i]]);ii=np.array(slots[r]);jj=np.array(slots[s]);la=cap[ii[:,None],choice[ot],K[ot]].min(1);lb=cap[jj[:,None],choice[ot],K[ot]].min(1);score=-1
  for k in range(int(la.max())+1):
   vv=np.minimum(lb[None,:],cap[jj[None,:],ii[:,None],k]);total=k+vv;total[la<k,:]=-100;aa,bb=np.unravel_index(total.argmax(),total.shape);l=int(vv[aa,bb]);v=int(total[aa,bb])+int(init-K[r]-K[s]);score=max(score,v)
   if v>absbest[0]:
    cc=choice.copy();kk=K.copy();cc[[r,s]]=[ii[aa],jj[bb]];kk[[r,s]]=[k,l];absbest=(v,cc,kk)
  hist[score]=hist.get(score,0)+1
 av,cc,kk=absbest;w=np.vstack([pall[oid[cc[r]][:kk[r]]] for r in range(M) if kk[r]]);ack=checks(w)
 if not all(t['reason']=='ok' for t in ack.values()):raise ValueError(ack)
 nm0='deep' if mode=='deep' else 'fixed';np.savetxt('audit_'+nm0+'.csv',w,delimiter=',',fmt='%.16g');Path('audit_'+nm0+'.json').write_text(json.dumps(dict(maximum=av,pair_count=len(pairs),histogram=hist,starting_long_rows=long_single[0],retainable_single_change_long_rows=long_single[1],v20=ack),indent=2))
 for epoch in range(3):
  rng.shuffle(pairs);moves=0
  for r,s in pairs[:145]:
   others=np.array([i for i in range(M) if i not in (r,s) and K[i]]);ii=np.array(slots[r]);jj=np.array(slots[s]);la=cap[ii[:,None],choice[others],K[others]].min(1);lb=cap[jj[:,None],choice[others],K[others]].min(1)
   recs=[];target=K[r]+K[s];ties=rng.random((len(ii),len(jj)))
   for k in range(min(int(la.max()),maxlen)+1):
    fit=la>=k
    if not fit.any():continue
    av=np.minimum(lb[None,:],cap[jj[None,:],ii[:,None],k]);total=k+av
    vv=np.argwhere(fit[:,None]&(total>=target))
    for aa,bb in vv:
     l=int(av[aa,bb]);recs.append((int(total[aa,bb]),float(ties[aa,bb]),int(ii[aa]),int(jj[bb]),k,l))
   recs.sort(reverse=True)
   for val,_,i,j,k,l in recs[:45]:
    if val==target and rng.random()>.10:continue
    c2=choice.copy();k2=K.copy();c2[[r,s]]=[i,j];k2[[r,s]]=[k,l];h=(tuple(c2[k2>0]),tuple(k2))
    if h in seen or not valid(c2,k2):continue
    seen.add(h);choice,K=c2,k2;moves+=1
    if (K.sum(),change(choice,K))>(best[0],bestvar):best=(int(K.sum()),choice.copy(),K.copy());bestvar=change(choice,K)
    break
  trace.append({'sweep':epoch,'exchanges':moves,'count':int(K.sum())})
 val,choice,K=best;p=np.vstack([pall[oid[choice[r]][:K[r]]] for r in range(M) if K[r]]);ck=checks(p)
 if not all(z['reason']=='ok' for z in ck.values()):raise ValueError(ck)
 nm='deep' if mode=='deep' else 'fixed';sel=[dict(bank=rows[r][0],row=rows[r][1],state=rows[r][3][slots[r].index(choice[r])],count=int(K[r])) for r in range(M) if K[r]]
 z=dict(mode=nm,initial=int(init),count=val,altered_rows=bestvar,trace=trace,v20=ck,selected=sel)
 Path('exchange_'+nm+'.json').write_text(json.dumps(z,indent=2));np.savetxt('exchange_'+nm+'.csv',p,delimiter=',',fmt='%.16g');print(nm,val,ck['decimal']['side'],trace,flush=True)
if __name__=='__main__':exchange('deep' if sys.argv[1]=='deep' else False)
