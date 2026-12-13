"""Frozen witnesses and low-cost audit replay. Run screen.py separately to regenerate the complete finite geometric screens."""
from fan import *
from exchange import exchange
for nm in ['left15_fixed','left8_fixed','exchange_fixed','exchange_deep','audit_fixed','audit_deep','control']:
 z=checks(np.loadtxt(nm+'.csv',delimiter=','));side=z['decimal']['side']
 if nm.startswith('left'):expect=json.load(open(nm.split('_')[0]+'.json'))['fixed']['v20']
 elif nm=='control':expect=json.load(open('gate.json'))['11']['v20']
 else:expect=json.load(open(nm+'.json'))['v20']
 if not all(s['reason']=='ok' and abs(float(s['side'])-float(expect[k]['side']))<5e-12 for k,s in z.items()):raise ValueError(nm)
 print(nm,side)
gate=json.load(open('gate.json'))
if [gate[k]['count'] for k in ('00','10','01','11')]!=[2,3,3,4]:raise ValueError('bad control')
if 'pairs' in sys.argv:
 reference=json.load(open('audit_deep.json'));exchange('deep');current=json.load(open('audit_deep.json'))
 if (current['histogram'],current['pair_count'],current['maximum'])!=(reference['histogram'],378,101):raise ValueError('pair-audit mismatch')
 print('all 378 two-row neighborhoods replayed')
