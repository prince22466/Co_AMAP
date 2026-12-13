"""Reevaluate cold finalist bytes, strict gate and paired budgets; sources opened only after freeze."""
from pathlib import Path
import sys,json,hashlib,statistics
from decimal import Decimal as DD
from transfer_patch import verify,group
def main(base,o):
 ss=[json.loads((o/f'cold_{i}.json').read_text()) for i in [0,1,2]];row={};arms={}
 for k,n in enumerate([50,53]):
  g=[r[k] for r in ss]; assert all(s['n']==n and s['count']==24 for s in g)
  for z in g:assert [u['source'] for u in g[0]['rows']]==[u['source'] for u in z['rows']] and all(u['divide_calls']==5600 for u in z['rows'])
  b=group(base/'s13.csv',n);inc=verify(b,n);I=DD(inc['decimal']['side']);out=[]
  for m,z in enumerate(g):
   bs=(o/f'coldbest_{m}_{n}.csv').read_bytes();v=verify(bs,n);M=max(DD(t['side']) for t in v.values());assert all(t['reason']=='ok' for t in v.values()) and str(M)==z['best'][0]
   assert z['pass_target']==sum(DD(u['side'])<=DD('7.92') for u in z['rows'] if u['side'])
   out.append(dict(arm=m,legal=z['legal'],pass_target=z['pass_target'],median=z['median'],subgrid=int(sum(DD(u['side'])<8 for u in z['rows'] if u['side'])),sha256=hashlib.sha256(bs).hexdigest(),v20=v,best_vs_S13=str(M-I),winning_seed=z['best'][1],by_initialization={s:sum(u['strict'] for u in z['rows'] if u['seed_kind']==s) for s in ['uniform','jittered grid']}))
  S=lambda u:DD(u['side']) if u['side'] else DD('Infinity')
  row[str(n)]=dict(s13=inc,arms=out,paired_strictly_narrower_coupled=[sum(S(x)<S(y) for x,y in zip(g[0]['rows'],z['rows'])) for z in g[1:]],equal_divide_calls_per_arm=24*5600)
 totals=[sum(row[n]['arms'][m]['pass_target'] for n in row) for m in [0,1,2]];gate=all(row[n]['arms'][0]['pass_target']>0 for n in row) and totals[0]>max(totals[1:]);Q=dict(arms={0:'coupled',1:'shuffled',2:'geometry only'},groups=row,total_diagnostic_gate_passes=totals,method_gate=bool(gate),actual_offers=sum(DD(z['best_vs_S13'])<0 for n in row for z in row[n]['arms']))
 (o/'cold_receipt.json').write_text(json.dumps(Q,indent=2));print(totals,gate,Q['actual_offers'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
