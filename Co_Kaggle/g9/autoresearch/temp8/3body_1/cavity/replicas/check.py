"""Reevaluate saved best rigid endpoints in the pinned v20 and audit paired cold traces."""
from pathlib import Path
import sys,json,hashlib,csv,io,statistics
from decimal import Decimal as DD
from transfer_patch import verify,group
def load(p):return json.loads(p.read_text())
def main(src,o):
 sha=lambda b:hashlib.sha256(b).hexdigest();OR={};receipts={}
 for n in [5,11,18,38]:
  bs=group(src,n);ck=verify(bs,n);OR[str(n)]=dict(sha256=sha(bs),v20=ck)
 for p in sorted(o.glob('*best_*.csv')):
  bs=p.read_bytes();rows=list(csv.DictReader(io.StringIO(bs.decode())));n=int(rows[0]['n']);assert len(rows)==n;ck=verify(bs,n);assert all(t['reason']=='ok' for t in ck.values());S=max(DD(t['side']) for t in ck.values());inc=DD(OR[str(n)]['v20']['decimal']['side']);receipts[p.name]=dict(n=n,sha256=sha(bs),worst_side=str(S),vs_exact_S13=str(S-inc),v20=ck)
 assert len(receipts)==18
 out={}
 for n in [11,18]:
  rr=[next(item for item in load(o/f'race_{m}.json') if item['n']==n) for m in [0,1,2]];assert all([r['start'] for r in rr[0]['rows']]==[r['start'] for r in q['rows']] for q in rr)
  assert len(set(q['divide_pass_budget'] for q in rr))==1
  for m,q in enumerate(rr):
   assert q['best'][0]==receipts[f'racebest_{m}_{n}.csv']['worst_side'] and q['success']==sum(r['pass_target'] for r in q['rows'])
   assert q['converged_without_hard_fit']==sum(max(r['pair'],r['wall'])<4e-9 for r in q['rows'])
  out[str(n)]=[dict(mode=m,starts=q['count'],success=q['success'],raw=q['converged_without_hard_fit'],best=q['best'][0],maximum_divide_passes=q['divide_pass_budget']) for m,q in enumerate(rr)]
 a,b=[load(o/f'pressure_{m}.json') for m in [0,1]];assert len(a['rows'])==len(b['rows'])==40 and [i['start'] for i in a['rows']]==[i['start'] for i in b['rows']]
 fn=lambda i:DD(i['side']) if i['side'] else DD('Infinity')
 for m,q in enumerate([a,b]):
  assert all(r['steps']==5600 for r in q['rows']);assert q['best'][0]==receipts[f'pressurebest_{m}.csv']['worst_side'];assert q['success']==sum(r['pass_target'] for r in q['rows'])
 wp=[dict(arm=m,starts=q['count'],legal=sum(r['side'] is not None for r in q['rows']),best=q['best'][0],median_of_legal=str(statistics.median(fn(i) for i in q['rows'] if i['side'])),gate_success=q['success'],raw_physical=q['converged_without_hard_fit']) for m,q in enumerate([a,b])]
 r=dict(input_sha=sha(src.read_bytes()),originals=OR,exact_best_layouts=receipts,race=out,n38=wp,n38_pressure_wins_including_one_failed_endpoint_as_loss=sum(fn(x)<fn(y) for x,y in zip(b['rows'],a['rows'])),genuine_offers=sum(DD(r['vs_exact_S13'])<0 for r in receipts.values()))
 (o/'checks.json').write_text(json.dumps(r,indent=2));print(r['race'],r['n38'],r['genuine_offers'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
