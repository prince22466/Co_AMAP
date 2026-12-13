"""Reevaluate the saved layouts, then open the n530 incumbent for comparison only."""
from pathlib import Path
import numpy as np,sys,json,hashlib,csv
from decimal import Decimal as D
from fit import base,scores,relations
from transfer_patch import verify,group
from transfer import read
from refit import separating_axes
def main(src,o):
 z=json.loads((o/'symbolic.json').read_text());shared=scores(z['442']['contact_histogram'],z['485']['contact_histogram']);assert len(shared)==8 and all(k.startswith('0/0/') for k in shared)
 raw=group(src,530);inc=verify(raw,530);S=D(inc['decimal']['side']);results={};h=hashlib.sha256((o/'symbolic.json').read_bytes()).hexdigest()
 for path in sorted([*o.glob('final_*_*.csv'),*o.glob('polished_*csv')]):
  bs=path.read_bytes();ck=verify(bs,530);assert all(x['reason']=='ok' for x in ck.values());q=read(path,[530])[530];r=0 if 'polished' in path.name else int(path.stem.split('_')[-1]);w=base(z['485']);rng=np.random.default_rng(90530+r)
  if r:w[:,:2]+=rng.normal(0,.045,(len(w),2));w[:,2]+=rng.normal(0,.013,len(w))
  ii,jj,ww=relations(w,shared);u,H=separating_axes(q,ii,jj);gg=((q[ii,:2]-q[jj,:2])*u).sum(1)-H;actual={}
  for cutoff in [1e-5,.01]:
   mask=abs(gg)<cutoff;actual[str(cutoff)]=dict(total=len(ii),tight=int(mask.sum()),frame_total=int(sum(jj>=485)),frame_tight=int(sum(mask&(jj>=485))))
  results[path.name]=dict(sha256=hashlib.sha256(bs).hexdigest(),v20=ck,vs_exact_S13=str(max(D(v['side']) for v in ck.values())-S),true_prior_contacts=actual)
 s={n:{k:verify(group(src,int(n)),int(n))[k]['side'] for k in ['decimal']} for n in z}
 report=dict(original_sha=hashlib.sha256(raw).hexdigest(),original_v20=inc,source_sides=s,symbolic_sha=h,learned_role_probability_pairs=shared,descriptors={n:{'wall_lengths':list(map(len,k['wall_order'])),'edges':len(k['edges']),'physical_contacts':sum(x[-1] for x in k['edges'])} for n,k in z.items()},results=results)
 (o/'checks.json').write_text(json.dumps(report,indent=2));print('inc',S,[(name,r['vs_exact_S13']) for name,r in results.items()])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
