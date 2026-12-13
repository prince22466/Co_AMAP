"""Static verifier: no span search or fitted model. Independent projection calculations."""
from pathlib import Path
import numpy as np
from mpmath import mp,iv
from decimal import Decimal as D
import io,csv,json,sys,hashlib
import pandas as pd
from transfer_patch import verify
mp.dps=55;iv.dps=60
sha=lambda b:hashlib.sha256(b).hexdigest()

def walk(b):
    yield 'decimal',list(csv.DictReader(io.StringIO(b.decode())))
    for l in ['round_trip','default']:
        yield l,pd.read_csv(io.BytesIO(b),float_precision=None if l=='default' else l).astype(str).to_dict('records')

def checkangles():
    # Verify each padded endpoint independently against interval trigonometry.
    tick=np.arange(1920)*(np.pi/960)
    tab=np.floor(1e7*np.c_[np.cos(tick),.5*(abs(np.cos(tick))+abs(np.sin(tick)))]).astype(int)-2
    for j in range(len(tab)):
        a=iv.pi*j/960;c,s=iv.cos(a),iv.sin(a)
        assert iv.mpf(int(tab[j,0]))<=c*10**7
        assert iv.mpf(int(tab[j,1]))<=((abs(c)+abs(s))/2)*10**7
    return len(tab)

def verify_rows(rows,axis,mid,reference,contacts):
    n=len(rows)
    assert [int(r['square_id']) for r in rows]==list(range(n))
    p=[(mp.mpc(r['x'],r['y']),mp.mpf(r['angle']))for r in rows]
    vertices=[];directions=[]
    for i,(z,a) in enumerate(p):
        e=mp.exp(mp.j*a);directions.append(e)
        vertices.append([z+e*(mp.mpc(x,y)/2)for x in (-1,1)for y in (-1,1)])
        if axis is not None:
            assert abs(a-mp.pi*int(mid[i])/1920)<mp.mpf('1e-14')
            assert max(abs((z-reference[i]).real),abs((z-reference[i]).imag))<=.24000001
    least=mp.inf;branches=mp.inf;row=0;changed=[];edges={}
    # Rebuild corners and test projections along every physical face family.
    for i in range(n):
        for j in range(i+1,n):
            mx=-mp.inf
            for k in (0,1,4,5):
                u=directions[i if k<4 else j]*(mp.j if k%4 else 1)
                a=[(t*u.conjugate()).real for t in vertices[i]]
                b=[(t*u.conjugate()).real for t in vertices[j]]
                l=min(a)-max(b);r=min(b)-max(a);mx=max(mx,l,r)
                if axis is not None:
                    if int(axis[row])==k:branches=min(branches,l)
                    if int(axis[row])==k+2:branches=min(branches,r)
            least=min(least,mx);edges[i,j]=mx
            if contacts is not None:
                g=contacts[i,j]
                if (g<1e-6 and mx>1e-4)or(g>1e-4 and mx<1e-6):changed.append([i,j])
            row+=1
    assert row==n*(n-1)//2 and least>0
    if axis is not None:assert branches>0
    return dict(pairs=row,min_gap=mp.nstr(least,16),min_chosen=mp.nstr(branches,16) if axis is not None else None,changed=changed),edges,[z for z,a in p]

def check(o,rec,axis=None,mid=None,ref=None,edges=None):
    raw=(o/rec['name']).read_bytes()
    assert rec['sha']==sha(raw)
    v=verify(raw,rec['n'])
    assert all(t['reason']=='ok' and t['side']==rec['routes'][k]['side']for k,t in v.items())
    assert max(D(u['side'])for u in v.values())==D(rec['worst'])
    z={};orig=None
    for key,rows in walk(raw):
        report,c,p=verify_rows(rows,axis,mid,ref,edges)
        z[key]=report
        if key=='decimal': orig=(c,p)
        if axis is not None:
            assert report['changed']==rec['changed_pairs']
            assert D(rec['worst'])>D('5.610')
    return z,orig

def main(o):
    r=json.loads((o/'result.json').read_text())
    assert r['plan']==sha(Path(__file__).with_name('PLAN.md').read_bytes())
    summary=dict(angle_ticks=checkangles(),groups={})
    out=summary['groups']
    out['control26'],(edges,ref)=check(o,r['26'])
    ref=[z/(1+mp.mpf('2e-9'))for z in ref]
    out['control22'],_=check(o,r['22'])
    assert D(r['22']['worst'])<D('5.610')
    for v in [0,1]:
        a=np.load(o/f'arm{v}.npz');dom=a['domain'];t=r[f'arm{v}'];c=t['counts']
        assert len(t['probes'])==len(a['candidates'])<=16
        assert c['attempted']==sum(c[k]for k in ('survived','wall','direction','component','angle','endmask'))<=4096
        # Both child nodes are generated for every expanded parent.
        assert 1+2*(c['survived']-c['dropped_by_rank'])==c['attempted']+c['unchecked']
        seen=set();buckets=set()
        for d,(z,row) in enumerate(zip(t['probes'],a['candidates'])):
            state=row[:156].reshape(26,6);lab=row[156:-2]
            assert ((state[:,::2]>=dom[:,::2])&(state[:,1::2]<=dom[:,1::2])&(state[:,::2]<=state[:,1::2])).all()
            assert np.all((0<=lab)&(lab<8)) and len(lab)==325
            mid=state[:,4]+state[:,5];key=(tuple(mid),tuple(lab))
            assert key not in seen;seen.add(key)
            assert z['id']==row[-2] and z['depth']==row[-1] and row[-2]//256 not in buckets
            buckets.add(row[-2]//256)
            out[z['name']],_=check(o,z,lab,mid,ref,edges)
    raw=(json.dumps(summary,indent=2)+'\n').encode()
    file=o/'audit.json'
    if file.exists(): assert file.read_bytes()==raw
    else:file.write_bytes(raw)
    print('validated',len(out),'groups x 3; min independent SAT gap',min(float(d['min_gap'])for x in out.values()for d in x.values()))
if __name__=='__main__':main(Path(sys.argv[1]))
