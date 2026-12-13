"""Audit saved calibration, including material SAT and the three pinned transports. Reads no donor or target CSV."""
import csv,hashlib,io,itertools,json,sys
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
iv=mp.iv;iv.dps=55;I=iv.mpf
ROOT=Path(__file__).resolve().parent
def need(k,m):
    if not k:raise ValueError(m)
def h(x):return hashlib.sha256(x).hexdigest()
def sat(rows):
    geom=[(I(r['x']),I(r['y']),iv.cos(I(r['angle'])),iv.sin(I(r['angle'])))for r in rows]
    low=None
    for (x,y,c,s),(X,Y,C,S)in itertools.combinations(geom,2):
        a=[]
        for nx,ny in ((c,s),(-s,c),(C,S),(-S,C)):
            p=abs((x-X)*nx+(y-Y)*ny)
            for u,v in ((c,s),(C,S)):p-=(abs(u*nx+v*ny)+abs(-v*nx+u*ny))/2
            a.append(p.a)
        z=max(a);need(z>=0,'unproven physical nonoverlap');low=z if low is None else min(low,z)
    return int((low*10**13).a)
def verify(n,data):
    r={}
    for route,opt in [('raw',None),('round_trip','round_trip'),('default',None)]:
        src=data if route=='raw'else pd.read_csv(io.StringIO(data),float_precision=opt).to_csv(index=False)
        rows=list(csv.DictReader(io.StringIO(src)));need(len(rows)==n and [int(r['square_id'])for r in rows]==list(range(n)),'ids')
        _,_,side,msg=metric(n,rows);need(msg=='ok',msg);r[route]=dict(side=side,physical_minimum_SAT_gap_lower_units_1e13=sat(rows))
    return r
def text_for(rows):
    return 'square_id,x,y,angle\n'+''.join(','.join(row)+'\n'for row in rows)
def audit():
    D={};s='frontier.cpp';need(h((ROOT/s).read_bytes())=='d67e0b5351b6ccdc3a8376e3e902a38f0a9ff6171dac85243881f14d317bfda3','source hash')
    for arm,name in enumerate(('symbolic','committed')):
        txt=(ROOT/f'arm{arm}.txt').read_text();rows={};depth=[]
        for line in txt.splitlines():
            if line.startswith('depth'):
                f=line.split();depth.append([int(f[i])for i in(1,3,5,7)])
            elif line.startswith('work'):
                f=line.split();work={f[i]:int(f[i+1])for i in range(0,len(f),2)}
            elif line and line[0].isdigit():
                n,j,x,y,a=line.split(',');rows.setdefault(int(n),[]).append([j,x,y,a])
        need(set(rows)=={8,9} and depth[-1][:3]==[10,0,0] and work['work']==94500,'calibration gate')
        layouts={}
        for n,v in rows.items():
            data=text_for(v);fp=ROOT/f'{name}_{n}.csv';need(fp.read_text()==data,'archive traceback');layouts[n]=dict(sha256=h(data.encode()),tilted=sum(float(row[-1])!=0 for row in v),checks=verify(n,data))
        D[name]=dict(work=work,depth_columns=['depth','admitted_terminal_nodes','beam_kept','cumulative_charged_nodes'],depth=depth,verified=layouts,max_count=9)
    f=(ROOT/'fixture.csv').read_text();rs=list(csv.DictReader(io.StringIO(f)))
    need([(r['x'],r['y'])for r in rs]==[('2','.5'),('.9','1.29'),('3.1','1.29'),('2','2.19')],'fixture identity')
    return dict(inputs='synthetic calibration only; n11/n38 reference coordinates never loaded',source_sha256=h((ROOT/s).read_bytes()),trial_side='3.9395',gate='11 legal at <3.94 and better than matched committed-x',fixture=dict(expired='k=0',survivors=[1,2],required='x2-x1 >=2',positive=[.9,3.1],negative=[1.2,2.8],negative_independent_marginals=True,negative_joint=False,positive_route_checks=verify(4,f)),
               arms=D,both_stopped_at_finite_depth_10_branch_budget=True,gate_pass=False,n38_started=False)
if __name__=='__main__':print(json.dumps(audit(),indent=2))
