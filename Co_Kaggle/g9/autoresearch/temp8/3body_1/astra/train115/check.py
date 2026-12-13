"""Recheck immutable layouts, every unsplit matching certificate and optional continuous case-split bound."""
from bound import *
from split import run as split
for name,case in cases.items():
 r=json.load(open(name+'.json'));a,b,pa,pb=case;A=thresholds(np.deg2rad(a),10.98,0,pa);B=thresholds(np.deg2rad(b),10.98,1,pb);z=json.load(open('continuous_bound.json'))[name];m=z['match']
 if len({v[0] for v in m})!=len(m) or len({v[1] for v in m})!=len(m) or any(clash(A[i],B[j])<=1e-8 for i,j in m) or len(A)+len(B)-len(m)!=z['upper']:raise ValueError(name)
 for key in ('fixed','free'):
  p=np.loadtxt(name+'_'+key+'.csv',delimiter=',');ck=checks(p)
  if len(p)!=r[key]['count'] or not all(v['reason']=='ok' and abs(float(v['side'])-float(r[key]['v20'][k]['side']))<5e-12 for k,v in ck.items()):raise ValueError(name+key)
 print(name,r['fixed']['count'],r['free']['count'],'unsplit continuous upper',z['upper'])
g=json.load(open('gate.json'))
if [g[k]['count'] for k in ('00','10','01','11')]!=[6,6,6,8] or not all(v['reason']=='ok' for v in checks(np.loadtxt('control.csv',delimiter=',')).values()):raise ValueError('control')
if 'continuous' in sys.argv:
 expected=json.load(open('split_receipt.json'));split()
 if expected!=json.load(open('split_receipt.json')):raise ValueError('split mismatch')
