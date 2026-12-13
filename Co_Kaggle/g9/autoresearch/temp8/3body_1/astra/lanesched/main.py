from scheduler import *
def search(n,L,seed,swaps=48):
 Q=start(n,L,seed);rng=np.random.default_rng(9000+seed)
 # Only schedules passing true open-band resource capacity are allowed in the archive.
 cand=[];valid=0;pairs=[];screens=0
 for a in range(4):
  s=make(Q,L,seed+1342*a)
  if s is None:continue
  p=project(Q,L,s);cur=(sat(p)[0],p,s);cand.append(cur)
  for k in range(swaps):
   ss=variant(Q,cur[2],L,rng);pp=project(Q,L,ss);screens+=1
   if pp is None:continue
   valid+=1;e=sat(pp)[0];cand.append((e,pp,ss))
   if e<cur[0]or rng.random()<.06:cur=(e,pp,ss)
 if not cand:return dict(valid=0),{}
 # Freeze the shortlist before solving physical SAT; both arms get the same
 # initial points and exactly the same number of joint center/angle refits.
 cand=sorted(cand,key=lambda z:z[0]);starts=[]
 for z in cand:
  if any(np.linalg.norm(z[1][:,:2]-p[1][:,:2])<.05 for p in starts):continue
  starts.append(z)
  if len(starts)==3:break
 best={};results=[]
 for ix,(e,p,s) in enumerate(starts):
  for name,ss in [('free',None),('tracks',s)]:
   a=relax(p,L,ss);sol=finish(a,ss,L+1.6);end=None if sol is None else sol[0];results.append(dict(start=ix,arm=name,initial_energy=e,after_energy=sat(a)[0],side=end))
   if sol is not None and end<best.get(name,(1e10,))[0]:best[name]=(end,sol[1],ss)
 return dict(valid=valid,tried=screens,starts=len(starts),results=results),best
if __name__=='__main__':
 for n,L in [(11,3.98),(18,4.98)]:
  log=[];top={}
  for k in range(6):
   d,w=search(n,L,1001+k);d['seed']=1001+k;log.append(d)
   for arm,(side,p,s)in w.items():
    if side>=top.get(arm,100):continue
    top[arm]=side;np.savetxt(f'n{n}_{arm}.csv',p,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');Path(f'n{n}_{arm}_schedule.json').write_text(json.dumps(s))
   print(n,k,top,flush=True)
  Path(f'r{n}.json').write_text(json.dumps(log,indent=2))
