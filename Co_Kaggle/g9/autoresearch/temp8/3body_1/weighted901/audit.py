"""Static check only. No optimization or proposal generation."""
import sys,json,collections,itertools
from pathlib import Path
import pandas as pd
from transfer_patch import verify
from model import *

def read(name):return json.loads((out/name).read_text())
def labels(m,a):
    return [''.join(chr(65+i)for i in m.ij[k])for k in sorted(a)]
def transport(m,a,fn,b):
    bb=(out/fn).read_bytes()
    assert sha(bb)==b['sha'] and b['ok'] and verify(bb,m.n)==b['v20']
    report={}
    for how,v in b['v20'].items():
        assert v['reason']=='ok'
        rows=triples(bb) if how=='decimal' else [tuple(F(a[t])for t in ('x','y','angle'))for a in pd.read_csv(io.BytesIO(bb),float_precision=None if how=='default'else how).astype(str).to_dict('records')]
        assert all(t==0 for x,y,t in rows)
        assert all(abs(q-z)<=m.d for p,r in zip(rows,m.p)for q,z in zip(p[:2],r[:2]))
        wall=m.w/2-max(abs(x)+F(1,2)for p in rows for x in p[:2])
        true=min(max(abs(p[0]-q[0]),abs(p[1]-q[1]))-1 for p,q in itertools.combinations(rows,2))
        def gap(k,h):
            i,j=m.ij[k];nx,ny=m.menu[k][h]['n']
            assert abs(nx)+abs(ny)==U
            return (nx*(rows[i][0]-rows[j][0])+ny*(rows[i][1]-rows[j][1]))/U-1
        chosen=min(gap(k,a.get(k,0))for k in range(len(m.ij)))
        miss=min(-gap(k,0)for k in a)
        assert min(chosen,true,wall)>=F('2e-8') and miss>=F('1e-5')
        sd=max(max(a)-min(a)for a in list(zip(*rows))[:2])+1
        assert sd==F(v['side'])<=m.w
        report[how]=dict(width=str(sd),min_gap=str(true),min_chosen=str(chosen),wall=str(wall),retired=str(miss))
    return report

def pressure(m,rec):
    a=dict(rec['assignment']);w=dict(rec['weights']);assert sum(w.values())>0
    # In the toys, all nonzero terms are axial and yaws fixed. Reconstruct
    # the box bound from first principles, without the integer residual code.
    coeff=collections.Counter();rhs=F(0);wt=collections.Counter()
    for idx,(p,row,z,bodies)in enumerate(m.rows(a)):
        if idx not in w:continue
        ww=w[idx];assert ww>0
        if p>=0:
            i,j=m.ij[p];axis=m.menu[p][a.get(p,0)]['n'];wt[p]+=ww
            b=sum((m.p[i][d]-m.p[j][d])*axis[d]/U for d in (0,1))-1
            for d in (0,1):
                coeff[3*i+d]-=ww*F(axis[d],U)
                coeff[3*j+d]+=ww*F(axis[d],U)
        else:
            c,= [(col,val)for col,val in row if col%3!=2 and val]
            col,num=c
            assert abs(num)==S
            b=m.w/2-F(1,2)-m.p[col//3][col%3]*F(num,S)
            coeff[col]+=ww*F(num,S)
        assert b==F(z,m.K)
        rhs+=ww*(b+F(bodies,S))
    demand=-rhs-m.d*sum(abs(v)for v in coeff.values())
    assert demand==F(int(rec['D_star']),m.K)
    D,caps,loads=m.cut(a,w)
    assert D==int(rec['D_star']) and wt==loads
    assert sha(json.dumps([list(e) for e in sorted(caps.items())]).encode())==rec['capacity_digest']
    for k,cs in caps.items():
        i,j=m.ij[k];old=m.menu[k][a.get(k,0)]['n']
        for d,entry in zip(cs,m.menu[k]):
            x,y=[F(z-t,U) for t,z in zip(old,entry['n'])]
            # Exact support change in either axis is zero for the toys.
            exact=max(F(0),x*(m.p[i][0]-m.p[j][0])+y*(m.p[i][1]-m.p[j][1])+2*m.d*(abs(x)+abs(y)))
            assert F(d,loads[k]*m.K)>=exact
    assert demand/(sum(w.values()))<=F(str(rec['sigma']))+F('1e-9')
    return dict(bound=str(demand/sum(w.values())),loads=labels(m,loads),changed=labels(m,a)),D,caps

def fixture(name):
    m=Model(name);s=read(name+'.json')
    assert m.describe()==s['model']==read(name+'_root.json')['model']
    assert read(name+'_root.json')['root']==s['root']
    a,D,caps=pressure(m,s['root']);assert D>0
    cuts=[(D,caps)];lpids.append(s['root']['lp'])
    report={'root':a}
    for arm in ('treatment','control'):
        armdata=s['arms'][arm];A=[];report[arm]=A
        for r in armdata['history']:
            info=r['relaxed'];b,E,cc=pressure(m,info)
            lpids.append(info['lp'])
            if arm=='treatment':
                k=r['master'];assert k['exact_pay'] and k['status']==0;masters.append(k['milp'])
                c=dict(info['assignment'])
                assert all(sum(vec[c.get(e,0)] for e,vec in cap.items())>=D0 for D0,cap in cuts)
                if E>0:cuts.append((E,cc))
            if 'survivor' in r:
                assert arm=='treatment' and E<=0
                t=r['survivor'];assert t['constructive']['sigma']<0
                lpids.extend([t[key]['lp']for key in ('hard','constructive')])
                b['routes']=transport(m,dict(info['assignment']),t['file'],t['byte_check'])
            else:assert E>0
            A.append(b)
        assert armdata['stop']==('verified' if arm=='treatment' else 'control-exhausted')
    if name=='A':
        assert report['treatment'][0]['loads']==['AB','BD']
        assert report['treatment'][1]['changed']==['BC']
    else:
        assert report['treatment'][0]['loads']==['EF','FG','GH']
        assert report['treatment'][1]['changed']==['CD','EF']
        assert report['control'][1]['changed']==['AB','CD']
    return report

if __name__=='__main__':
    src=Path(sys.argv[1]);out=Path(sys.argv[2])
    lpids=[];masters=[]
    answer={t:fixture(t)for t in ('A','B')}
    p=read('precheck.json');assert p['plan']==sha(Path(__file__).with_name('PLAN.md').read_bytes()) and p['board']==BOARD
    cusp=read('cusp.json')['cusp']
    assert cusp==p['cusp'] and set(map(tuple,cusp['affines']))=={(S//2,S//2),(S//2,-S//2)}
    for t,val,h,g in cusp['checks']:
        c,s=trig(F(str(t)))
        assert abs(F(str(val))-(F(1,2)+abs(F(str(t)))/2))<F('1e-15')
        assert abs(F(str(val))-F(c+abs(s),2*Q))+F(1,Q)<F(R,S)
    answer['cusp_max_error']=max(v[-1] for v in cusp['checks'])
    bb=source(src);assert sha(bb)==p['group'] and p['routes']==verify(bb,901)
    m=Model('real',bb);s=read('real.json')
    assert m.describe()==s['model']
    # Integer all-pairs check, independent of the original KD-tree cutoff.
    pp=m.pts
    ij=[(i,j)for i,j in itertools.combinations(range(m.n),2) if
        ((pp[i][0]-pp[j][0])**2+(pp[i][1]-pp[j][1])**2)*10**6<=(1768*m.X)**2]
    assert ij==m.ij
    for menu in m.menu:
        for x,y in [p['n'] for p in menu]:
            assert (U-10)**2<=x*x+y*y<=(U+10)**2
    assert len(s['probes'])==1 and s['stop']=='diagnostic-status' and 'root' not in s and 'arms' not in s
    first=s['probes'][0]
    assert first['status']==1 and 'Time limit' in first['message'] and 'HiGHS Status 13' in first['message']
    lpids.append(first['lp']);assert sorted(lpids)==list(range(1,15)) and sorted(masters)==list(range(1,5))
    events=list(map(json.loads,(out/'events.jsonl').read_text().splitlines()))
    assert events[-1]['counts']==dict(lp=14,milp=4) and events[-1]['cpu']<150
    answer['real']=dict(pairs=len(ij),far_omitted=m.n*(m.n-1)//2-len(ij),rows=s['model']['rows'],
        wall_rows=len(m.walls),native=s['model']['native'],pivots=s['model']['pivot'],attempts=1,
        diagnostic=first['message'],unbounded_attempts=0,assignments=0,certificates=0)
    answer['total']=events[-1]['counts']
    print(json.dumps(answer,indent=2,sort_keys=True))
