"""Independent polygon overlap classification and archived four-parser checks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ..ultra_58_crossweave.receipt import audit
from .shear import V20,native,value

def cross(x,y):return float(x[0]*y[1]-x[1]*y[0])

def shape(p,s,k):
    c=np.cos(p[2]);d=np.sin(p[2]);u=np.array([c,d]);v=np.array([-d,c])+k*u
    B=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    return p[None,:2]+s*(B[:,0,None]*u+B[:,1,None]*v)

def clip(a,b):
    # Independent Sutherland-Hodgman polygon clipping, then shoelace area.
    q=list(a)
    for x,y in zip(b,np.roll(b,-1,axis=0)):
        e=y-x;out=[]
        if not len(q):return 0.
        for u,v in zip(q,q[1:]+q[:1]):
            s,t=cross(e,u-x),cross(e,v-x)
            if s>=0:out.append(u)
            if (s>=0)!=(t>=0):out.append(u+(v-u)*s/(s-t))
        q=out
    if len(q)<3:return 0.
    return .5*abs(sum(cross(u,v) for u,v in zip(q,q[1:]+q[:1])))

def compare(out):
    native(out)
    g=np.random.default_rng(55092);hit=0
    determinant_gap=0.
    for _ in range(192):
        p=g.uniform(-.75,.75,(2,3))
        p[1,:2]+=g.uniform(-.9,.9,2)
        s=g.uniform(.52,1.,2);k=g.uniform(-.28,.28,2)
        q,r=shape(p[0],s[0],k[0]),shape(p[1],s[1],k[1])
        a=clip(q,r); e,_,v=value(p,s,k,8.)
        for t,z in zip((q,r),s):
            determinant_gap=max(determinant_gap,abs(clip(t,t)-z*z))
        assert (a>0)==(e>0),(a,e,p)
        hit+=a>0
    assert determinant_gap<1e-12
    return dict(cases=192,overlapping=int(hit),shape_area_error=determinant_gap)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('paired',type=Path)
    args=a.parse_args();R=args.primary;D=args.paired
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    A=json.loads((R/'report.json').read_text());B=json.loads((D/'report.json').read_text())
    def check(folder,w):
        w0=audit(folder/w['file'],max(x['wall_max'] for x in w['routes'].values())+4e-10)
        assert abs(w0['side']-w['side'])<1e-12
        return dict(n=w0['n'],side=w0['side'])
    rows=[];controls=[];compression=[];pair=[]
    for row in A['production']:
        w=row['witness'];m=row['arm'];s=row['seed'];folder=R/f'production_{s}_{m}'
        rows.append((s,m,check(folder,w),row['trace'][-1]['new_contacts']))
    for row in A['controls']:
        k=row['removed']
        for q in row['r']:
            if 'witness' in q:
                controls.append((k,q['arm'],check(R/f'recover_{k}_{q["arm"]}',q['witness'])))
    for row in B['legal_compress']:
        m=row['mode'];compression.append((m,check(D/f'compression_{m}',row['witness']),row['steps']))
    for row in B['rows']:
        s=row['case'];m=row['mode']
        pair.append((s,m,check(D/f'pair_{s}_{m}',row['witness'])))
    P=compare(D)
    keys=('plain','quadrants','shuffled')
    metrics=dict(lead={m:min(q[2]['side'] for q in rows if q[1]==m) for m in keys},
                 median_new_near_contacts={m:int(np.median([q[3] for q in rows if q[1]==m])) for m in keys},
                 coherent_wins_vs_plain=int(np.sum([x[2]['side']<y[2]['side']
                 for x,y in zip([q for q in rows if q[1]=='quadrants'],[q for q in rows if q[1]=='plain'])])),
                 min_true_polished=min(row[1]['side'] for row in compression),
                 paired_best=min(row[2]['side'] for row in pair))
    assert len(rows)==15 and len(controls)==5 and len(compression)==3 and len(pair)==12
    assert metrics['min_true_polished']>10 and not A.get('n92')
    z=dict(native_polygon_check=P,gradient_max=A['grad_error'],primary_metrics=metrics,
           ranked=rows,material_controls=controls,legal_compression=compression,n89_to_91=pair,
           sha_primary=hashlib.sha256((R/'report.json').read_bytes()).hexdigest(),
           sha_paired=hashlib.sha256((D/'report.json').read_bytes()).hexdigest())
    (D/'receipt.json').write_text(json.dumps(z,indent=2)+'\n')

if __name__=='__main__':main()
