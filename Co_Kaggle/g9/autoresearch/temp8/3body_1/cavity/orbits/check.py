from experiment import *
import slp,solver
def run(src,out):
 z=json.loads((out/'plan.json').read_text());inv=json.loads((out/'inventory.json').read_text());j=np.array(z['reflection']);pp={};ars=[json.loads((out/f'arm_{k}.json').read_text()) for k in (0,1)]
 for x,y in zip(*[a['rows'] for a in ars]):assert x['shared_start_sha']==y['shared_start_sha']
 for mode,r in enumerate(ars):
  k=r['best'][1];pp[f'arm_{mode}']=read(out/f'final_{mode}_{k}.csv',[377])[377]
 inc=verify(group(src,377),377);p=ctr(read(src,[377])[377]);pp['source_control']=p;S=Sym(p,j,False)
 # Terminal resolving only, identical settings & zero applied perturbation after branch selection.
 slp.PAD=solver.PAD=4e-9;rows=[]
 for name,w in pp.items():
  b=serialize(w);vs=verify(b,377) if name!='source_control' else inc;ini=max(DD(t['side']) for t in vs.values() if t['reason']=='ok');w=canon(w,j);best=ini
  if name=='source_control':b=group(src,377)
  ledger=[]
  for t in [.0009,.00045,.00021,.00009,.000041,.000018,.000008,.0000035,.0000015,.00000065,.00000027,.00000012]:
   rn=[]
   for _ in range(2):
    q=local(w,S,t)
    if q is None:rn.append(None);break
    sc=length(q);rn.append(sc)
    if sc<float(best)-2e-11:
     ss,cb,v=exact(q)
     if ss and ss<best:best=ss;w=q;b=cb;vs=v;continue
    break
   ledger.append(rn)
  hh=hashlib.sha256(b).hexdigest();(out/f'neutral_{name}.csv').write_bytes(b);vv=verify(b,377);win=all(vv[k]['reason']=='ok' and DD(vv[k]['side'])<DD(inc['decimal']['side']) for k in inc)
  rows.append(dict(input=name,initial=str(ini),final=str(best),delta_vs_original=str(DD(vv['decimal']['side'])-DD(inc['decimal']['side'])),proper_win=win,neutral_search=ledger,pose_rms_odd=float(np.mean(symmetry_delta(w,j)**2)**.5),sha256=hh,v20=vv))
  print(name,str(best),'win',win,flush=True)
 f=json.loads((out/'fixture.json').read_text());fi=[]
 for k,r in enumerate(f['arms']):
  for fn,field in [(f'fixture_phase_{k}.csv','phase1_v20'),(f'fixture_final_{k}.csv','final_v20')]:assert verify((out/fn).read_bytes(),len(f['initial']))==r[field]
 for a,r in enumerate(ars):
  for i,t in enumerate(r['rows']):
   if t['released']:
    for n,key in [('phase','phase1_v20'),('final','final_v20')]:
     bb=(out/f'{n}_{a}_{i}.csv').read_bytes();assert verify(bb,377)==t[key]
 outc=dict(inventory_real_counts=len(inv),source_verification=inc,source_involution=bool(np.all(j[j]==np.arange(377))),fixed_orbits=int((j==np.arange(377)).sum()),paired_orbits=int((j!=np.arange(377)).sum()//2),neutral_precision_followup=rows)
 (out/'checks.json').write_text(json.dumps(outc,indent=2))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
