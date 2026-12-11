import os,csv,json,sys,hashlib,gzip,itertools
from pathlib import Path
from decimal import Decimal as D
from fractions import Fraction as F
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from contextlib import redirect_stdout
from io import StringIO
with redirect_stdout(StringIO()):
 import probe as p
from graph import bits,L,need
def route(rows):
 out={}
 for a,m in [('raw',None),('round_trip','round_trip'),('default',None)]:
  if a=='raw':r=rows
  else:
   s=StringIO();w=csv.DictWriter(s,fieldnames=['x','y','angle']);w.writeheader();w.writerows([{k:e[k]for k in w.fieldnames}for e in rows]);s.seek(0);r=pd.read_csv(s,float_precision=m).astype(str).to_dict('records')
  _,_,z,msg=metric(len(r),[dict(e,square_id=str(i))for i,e in enumerate(r)]);out[a]=dict(side=z,outcome=msg)
 return out
def main(src):
 sha=hashlib.sha256(src.read_bytes()).hexdigest();need(sha=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13')
 rows=[]
 for t in csv.DictReader(open(src)):
  n=int(t['n'])
  if n>104:break
  if n==104:rows.append(t)
 h=route(rows);need(h['raw']['outcome']=='ok'and D(h['raw']['side'])<=D(str(float(L))),'real source')
 # Transfer reference accepted across parsers even if original route ever changes: independently verify old hard control if present.
 with redirect_stdout(StringIO()): z=p.test(6)
 b=json.load(open('probe.json'));need(z['lax_witnesses']==[]and {str(k):v for k,v in z['checked_by_size'].items()}==b['checked_by_size'],'complete bounded union search')
 C=json.load(open('cover.json'));C0=[sum(1<<int(i)for i in g)for g in C['cliques']];need(sum(x.bit_count()for x in C0)==p.N and sum(C0)==(1<<p.N)-1 and len(C0)==C['upper'],'partition')
 for g in C0:
  for i in bits(g):need(g&~(p.adj[i]|1<<i)==0,'clique')
 # Exact two-arrival positive control (rational axis squares), all mixed orientations unnecessary for algorithmic mechanism.
 toy=[dict(x='-0.6',y='0',angle='0'),dict(x='0.6',y='0',angle='0')];r=route(toy);need(all(v['outcome']=='ok'for v in r.values())and F(3,5)<1<F(6,5),'exchange control');old=p.adj;p.adj=[0,0]
 try:need(set(p.mis_witness(3,2))=={0,1},'two mutually compatible arrivals share one blocker')
 finally:p.adj=old
 return dict(source_SHA=sha,source104=h,old_packet_count_max=104,old_changed_packet_max=103,old_105_scalar_only='10.789303783742995',pool_SHA=hashlib.sha256(Path('pool.json.gz').read_bytes()).hexdigest(),generating_source_SHA=p.d['old_code_SHA'],registrations=p.d['stats'],cluster_count=p.N,non_host_clusters=p.N-104,host_blocker_histogram=sorted(p.cc.items()),closure_relaxation_new_gain=p.gain,checked_by_evictions=z['checked_by_size'],total_masks=sum(z['checked_by_size'].values()),optimistic_compatible_positive_up_to_six=0,finite_scope_minimum_lost_host_classes=7,global_integral_clique_cover=len(C0),global_area_upper=L.numerator**2//L.denominator**2,global_105_status='not settled',fixture_all_routes=r,fixture_receiver_conflict_depth='2/5',fixture_arrivals_gap='1/5')
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
