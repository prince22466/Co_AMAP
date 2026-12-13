"""Re-validate frozen end bytes directly from the sealed archive. No solver required."""
import pathlib,tarfile,io,json,hashlib,gzip,sys
import numpy as np
from decimal import Decimal
from prepare import verify,BASE
def seal():
 f=io.BytesIO()
 with tarfile.open(fileobj=f,mode='w',format=tarfile.USTAR_FORMAT) as tar:
  for p in sorted(BASE.glob('end_*_*.csv')):
   b=p.read_bytes();t=tarfile.TarInfo(name=p.name);t.mtime=0;t.size=len(b);t.mode=0o644;tar.addfile(t,io.BytesIO(b))
 (BASE/'witnesses.tar.gz').write_bytes(gzip.compress(f.getvalue(),compresslevel=9,mtime=0))
def check():
 e=[];out={};allw=[];sizes=[]
 with tarfile.open(BASE/'witnesses.tar.gz',mode='r:gz') as f:
  assert len(f.getmembers())==16
  for a in range(2):
   d=json.loads((BASE/f'arm_{a}.json').read_text());assert d['done']==8;ws=[];nfev=0;lt=[]
   for r in d['rows']:
    k=r['case'];raw=f.extractfile(f'end_{a}_{k}.csv').read();assert hashlib.sha256(raw).hexdigest()==r['sha256']
    ck=verify(raw,274);assert ck==r['pinned_v20'] and all(z['reason']=='ok' for z in ck.values())
    w=max(Decimal(z['side']) for z in ck.values());ws.append(w);lt+= [r['stages'][-1]['max_penetration']]
    nfev+=sum(z['nfev'] for z in r['stages']);e.append(dict(arm=a,case=k,sha256=r['sha256'],pinned_max=str(w)))
   k=int(np.argmin(ws));assert d['best']==[str(ws[k]),k,e[-8+k]['sha256']]
   out[str(a)]=dict(best_case=k,best_strict_max=str(ws[k]),best_sha256=e[-8+k]['sha256'],exact_candidates=len(ws),
                    evaluations=nfev,free_correction_lps=sum(map(lambda r:len(r['correction_attempts']),d['rows'])),
                    physical_below_fallback=sum(x<17 for x in ws),physical_gate_pass=sum(x<=Decimal('16.990') for x in ws),
                    final_constrained_box_soft_depth_range=[min(lt),max(lt)])
   allw.append(ws)
 delta=[float(a-b) for a,b in zip(allw[1],allw[0])]
 return dict(results=out,all=e,treatment_paired_wins=sum(d<0 for d in delta),paired_width_delta=delta,
             mean_paired_width_delta=float(np.mean(delta)),median_paired_width_delta=float(np.median(delta)))
if __name__=='__main__':
 if '--seal' in sys.argv:seal()
 print(json.dumps(check(),indent=2))
