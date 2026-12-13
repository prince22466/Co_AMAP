"""Static D4 schema, true full-square contacts, local metric audit; no fitting."""
from work import *
from transfer_patch import group,verify
from decimal import Decimal as DD
def main(src,o):
 z=json.loads((o/'symbolic.json').read_text());K=json.loads((o/'preflight.json').read_text());assert K['pass_gate'];n=K['n'];m=K['source'][1];T=K['target'];orig=verify(group(src,n),n);S=DD(orig['decimal']['side']);s=base(z,K);wo=K['ob_hist']['roles'];lower={}
 for tag,k in z.items():
  lower[tag]={}
  for hand in ['L','R']:
   p=[v for s,v in k['hand_hist'].items() if s.endswith('/'+hand) and s[:-2] in wo];b=[v for s,v in k['hand_hist'].items() if s.endswith('/'+hand)]
   lower[tag][hand]={'selected_count_hits':list(map(sum,zip(*p))),'all_count_hits':list(map(sum,zip(*b)))}
 # Orbit check includes all material/compass bins; no assumptions about typical poses.
 orbit=0
 for a in range(24):
  for b in range(24):
   for c in range(32):
    v=canon(a,b,c)
    for rot in range(4):
     assert canon(a,b,(c+8*rot)%32)==v and canon(-a%24,-b%24,(-c+8*rot)%32)==v;orbit+=2
 out={}
 for r in range(2):
  w=s.copy();rng=np.random.default_rng(62506+r)
  if r:w[:,:2]+=rng.normal(0,.026,(n,2));w[:,2]+=rng.normal(0,.009,n)
  E,roles=relations(w,K)
  for mde in range(2):
   for stg in ['hard','final']:
    f=o/f'{stg}_{mde}_{r}.csv';bs=f.read_bytes();ck=verify(bs,n);assert all(t['reason']=='ok' for t in ck.values());q=read(f,[n])[n];out[f.name]=dict(sha256=hashlib.sha256(bs).hexdigest(),v20=ck,vs_exact_S13=str(max(DD(t['side']) for t in ck.values())-S),true_contacts=inspect(q,E,m),after_best_global_translation_strict_box=trueviol(q,T))
 rep=dict(n=n,source_groups=K['source'],source_sides={k:verify(group(src,int(k)),int(k))['decimal']['side'] for k in z},target_box=T,incumbent=orig,incumbent_sha256=hashlib.sha256(group(src,n)).hexdigest(),symbolic_sha256=hashlib.sha256((o/'symbolic.json').read_bytes()).hexdigest(),D4_bin_invariance_checks=orbit,handed_calibration=lower,outputs=out)
 (o/'checks.json').write_text(json.dumps(rep,indent=2));print('exact S13',S,[(k,r['vs_exact_S13']) for k,r in out.items()])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
