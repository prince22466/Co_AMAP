from pathlib import Path
import numpy as np,json,hashlib,sys,csv,itertools
from decimal import Decimal as DD
from transfer_patch import verify,group
from refit import separating_axes
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
P=np.pi
def read(p):
 with p.open() as f:z=list(csv.DictReader(f));return np.array([[float(r[k]) for k in ['x','y','angle']] for r in z])
def graph(q,threshold):
 n=len(q);i,j=np.triu_indices(n,1);u,H=separating_axes(q,i,j);gap=((q[i,:2]-q[j,:2])*u).sum(1)-H;g=np.zeros((n,n),dtype=bool);g[i[gap<=threshold],j[gap<=threshold]]=True;return g|g.T
def comp(a,b):
 def edge(g):return {tuple(sorted(v)) for v in g.edges()}
 out={}
 for cut in [.00001,.001,.02,.05]:
  G=graph(a,cut);H=graph(b,cut);out[str(cut)]=dict(counts=[int(G.sum()//2),int(H.sum()//2)],isomorphic_unlabelled=any(np.array_equal(G,H[np.ix_(p,p)]) for p in itertools.permutations(range(len(G)))),degree_sequences=[sorted(map(int,g.sum(0))) for g in [G,H]])
 return out
def main(src,o):
 summaries={};e={}
 for n in [5,10]:
  J=json.loads((o/f'run_{n}.json').read_text());raw=group(src,n);inc=verify(raw,n);I=DD(inc['decimal']['side']);ch={}
  paths=[o/f'origin_{n}.csv',o/f'best_saddle_{n}.csv',o/f'best_random_{n}.csv',*sorted(o.glob(f'transition_{n}_*.csv'))]
  for p in paths:
   b=p.read_bytes();ck=verify(b,n);assert all(t['reason']=='ok' for t in ck.values());s=max(DD(t['side']) for t in ck.values());ch[p.name]=dict(sha256=hashlib.sha256(b).hexdigest(),v20=ck,vs_owned=str(s-I))
  assert J['gradient_calls_saddle']==J['gradient_calls_random']
  for t in J['stationary_trials']:
   if t['why']=='numerically_index_one':
    assert t['infinity_gradient']<2e-7 and t['lambda_one']<-.0009 and t['lambda_two']>2e-5 and t['second_step_eigenvalues'][0]<-.0009 and t['second_step_eigenvalues'][1]>2e-5 and t['spectral_hessian_difference']+3e-6<min(-t['lambda_one'],t['lambda_two'])
    if t['separated_legal_minima']:
     assert t['endpoints_RMS']>.06 and all(x['numerical_min'] for x in t['end_audit'])
  s0=J['best_saddle'][0];r0=J['best_random'][0];assert DD(s0)==max(DD(t['side']) for t in ch[f'best_saddle_{n}.csv']['v20'].values()) and DD(r0)==max(DD(t['side']) for t in ch[f'best_random_{n}.csv']['v20'].values())
  summaries[str(n)]=dict(incumbent=inc,checks=ch,gradient_calls_each=J['gradient_calls_random'],saddle_vs_random=str(DD(s0)-DD(r0)),anchors=J['anchored_attempts'],valid=J['verified_transition_attempts'],found_distinct_sides=sorted(set(round(float(max(DD(t['side']) for t in ch[p.name]['v20'].values())),6) for p in paths)))
 if (o/'transition_5_8_1.csv').exists():
  targets=['origin_5','transition_5_0_1','transition_5_8_1','best_random_5'];names=['original','narrower','intermediate','matched_random']
  for i in range(len(targets)):
   for j in range(i):
    e[f'{names[j]} vs {names[i]}']=comp(read(o/(targets[j]+'.csv')),read(o/(targets[i]+'.csv')))
 v=dict(counts=summaries,endpoint_nearcontact_graphs=e,strict_production_gate=False);(o/'checks.json').write_text(json.dumps(v,indent=2));print({n:(x['anchors'],x['saddle_vs_random']) for n,x in summaries.items()})
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
