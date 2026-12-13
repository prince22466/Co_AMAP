"""Static verifier: no assignment solver, LP or new experiment."""
import csv, io, hashlib, itertools, json, sys
from pathlib import Path
from decimal import Decimal as D
from mpmath import mp
import pandas as pd
from transfer_patch import verify
mp.dps=65
sha=lambda b:hashlib.sha256(b).hexdigest()
pairs=list(itertools.combinations(range(17),2))
ns=[(mp.cos(m*mp.pi/16),mp.sin(m*mp.pi/16)) for m in range(32)]

def rows(bb):
    yield 'decimal', list(csv.DictReader(io.StringIO(bb.decode())))
    for tag in ('round_trip','default'):
        yield tag,pd.read_csv(io.BytesIO(bb),float_precision=None if tag=='default' else tag).astype(str).to_dict('records')

def check(o,rec,old):
    bb=(o/rec['file']).read_bytes()
    assert sha(bb)==rec['sha'] and rec['legal']
    v=verify(bb,17)
    assert all(t['reason']=='ok' and t['side']==rec['routes'][k]['side'] for k,t in v.items())
    assert max(D(r['side']) for r in v.values())==D(rec['worst'])
    good={}
    for k,data in rows(bb):
        assert len(data)==17 and [int(r['square_id']) for r in data]==list(range(17))
        q=[tuple(mp.mpf(r[a]) for a in ('x','y','angle')) for r in data]
        B=[(mp.cos(a),mp.sin(a)) for x,y,a in q]
        assert all(abs(mp.sin(2*(a-rec['y'][i]*mp.pi/16)))<mp.mpf('1e-12') for i,(x,y,a) in enumerate(q))
        minimum=mp.inf;needed=[]
        for p,(i,j) in enumerate(pairs):
            def gap(m):
                u,v=ns[m];a,b=B[i];c,d=B[j]
                H=abs(a*u+b*v)+abs(a*v-b*u)+abs(c*u+d*v)+abs(c*v-d*u)
                return (q[i][0]-q[j][0])*u+(q[i][1]-q[j][1])*v-H/2
            g=gap(rec['z'][p]);minimum=min(minimum,g)
            if old[p]!=rec['z'][p] and gap(old[p])<mp.mpf('-.0001'):needed.append([i,j])
        assert minimum>0
        good[k]=dict(min_gap=str(minimum),necessary=needed)
    return good

def main(o):
    r=json.loads((o/'result.json').read_text())
    plan=Path(__file__).with_name('PLAN.md').read_bytes()
    assert sha(plan)==r['plan_sha'] and r['board']=='f6afd8c6'
    assert len(r['cases'])==len(r['src'])==3
    report=dict(checks={},cases=[]);mips=[];diff=0;nprice=0;wins=0;switched=False;fast=False
    def add_mip(t,menus):
        mips.append(t)
        assert t['nodes']<=512 and t['status'].endswith('Optimal)')
        a=t['check']
        assert all(m in menus[p] for p,m in enumerate(a['z']))
        assert max(abs(a['lp_side']-t['side']),abs(a['lp_side']-float(a['worst'])))<3e-6
        return a
    for k,(inp,case) in enumerate(zip(r['src'],r['cases'])):
        raw=(o/f'original{k}.csv').read_bytes()
        assert sha(raw)==inp['raw_hash'] and sha(raw).encode() in plan
        bb=(o/inp['file']).read_bytes()
        t=list(csv.reader(io.StringIO(raw.decode())))[1:]
        assert t==[row[3:] for row in list(csv.reader(io.StringIO(bb.decode())))[1:]]
        assert case['seed']==742+k==inp['seed']
        old=inp['z'];menus=[[[m] for m in old] for _ in range(2)]
        bulk=[inp,case['direct'],add_mip(case['mip'],menus[0])]
        assert bulk[1]['y']==inp['y'] and bulk[1]['z']==old
        base=min(bulk[1:],key=lambda a:D(a['worst']))
        assert case['baseline']['worst']==base['worst'] and D(base['worst'])<=D(inp['worst'])
        state=[base,base]; ndiff=0
        assert len(case['rounds'])==6
        for ri,rd in enumerate(case['rounds']):
            both=rd['props']
            pooled=[]
            for a,b in itertools.zip_longest(*both[::1 if ri%2==0 else -1]):
                for tup in (a,b):
                    if tup is not None and tup not in pooled:pooled.append(tup)
            assert rd['pool']==pooled[:8] and 2<=len(rd['pool'])<=8
            for arm,pr in enumerate(both):
                d=state[arm]['dual']
                top=sorted([p for p,t in enumerate(d) if t>1e-7],key=lambda p:(-d[p],p))[:4]
                assert [p for p,m in pr]==[p for p in top for _ in range(2)]
                assert all(0<=m<32 and m not in menus[0][p]+menus[1][p] for p,m in pr)
            s=rd['arms']; ndiff+=set(map(tuple,s[0]['selected']))!=set(map(tuple,s[1]['selected']))
            for h,arm in enumerate(s):
                price=arm['prices'];nprice+=len(price)
                assert [[j['p'],j['m']] for j in price]==rd['pool']
                ranking=lambda j: (j['deficit'] if h else (j['price'] if j['price'] is not None else float('inf')),j['p'],j['m'])
                assert arm['selected']==[[j['p'],j['m']] for j in sorted(price,key=ranking)[:2]]
                for p,m in arm['selected']:menus[h][p].append(m)
                trial=add_mip(arm['mip'],menus[h]);bulk.append(trial)
                if D(trial['worst'])<D(state[h]['worst']):state[h]=trial
                assert arm['kept']+'.csv'==state[h]['file']
        diff+=ndiff
        for item in bulk:
            report['checks'][item['file']]=check(o,item,old)
        for h,z in enumerate(state):
            endpoint=case['final'][h]
            assert z['file']==endpoint['name']+'.csv' and z['worst']==endpoint['worst']
            assert all(t['necessary']==[i['pair']for i in endpoint['necessary']] for t in report['checks'][z['file']].values())
        delta=min(D(base['worst']),D(state[1]['worst']))-D(state[0]['worst'])
        assert delta==D(case['delta']) and (delta>=D('.005'))==case['won']
        wins+=case['won']
        switched|=bool(case['won'] and case['final'][0]['necessary'])
        fast|=D(state[0]['worst'])<=D('4.84')
        report['cases'].append(dict(seed=case['seed'],different_selections=ndiff,delta=str(delta),
                 endpoint_hashes=[a['sha'] for a in state],wins=case['won']))
    assert r['counts']==dict(initial=3,milp=len(mips),check=len(mips),pricing=nprice)
    assert wins==r['wins'] and (wins>=2 and fast and switched)==r['pass_gate']
    report.update(verified=len(report['checks']),mip_count=len(mips),node_total=sum(x['nodes']for x in mips),
          max_nodes=max(x['nodes']for x in mips),unequal=diff,price_count=nprice,
          wins=wins,pass_gate=r['pass_gate'])
    answer=(json.dumps(report,indent=2)+'\n').encode()
    file=o/'audit.json'
    if file.exists(): assert file.read_bytes()==answer
    else:file.write_bytes(answer)
    print({k:v for k,v in report.items()if k!='checks'})
if __name__=='__main__':main(Path(sys.argv[1]))
