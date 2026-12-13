"""Reproduce the two-arm score and physical-contact statistics from saved bytes."""
from experiment import *
def check(src,out):
    base=json.loads((out/'registration.json').read_text())
    _,bb=read28(src);assert hashlib.sha256(bb).hexdigest()==base['donor_sha256']
    pairs={};by={}
    for phase in ['','hinge_']:
        arms=[];by[phase or 'single_sheet']={}
        for arm in [0,1]:
            r=json.loads((out/f'{phase}arm_{arm}.json').read_text());raw=(out/f'{phase}best_{arm}.csv').read_bytes()
            p=np.array([[float(z[k]) for k in ('x','y','angle')] for z in csv.DictReader(io.StringIO(raw.decode()))]);ck=verify(raw,29)
            assert all(t['reason']=='ok' for t in ck.values()) and ck==r['best'][-3] and hashlib.sha256(raw).hexdigest()==r['best'][-2]
            assert stats(p)==r['best'][-1]
            rows=json.loads(gzip.decompress((out/f'{phase}rows_{arm}.json.gz').read_bytes()));arms.append(rows)
            by[phase or 'single_sheet'][str(arm)]=dict(best=str(max(DD(t['side']) for t in ck.values())),sha256=r['best'][-2],starts=len(rows),evals=r['evals'],adjacency=r['best'][-1])
        assert all((u['it'],u.get('variant'))==(v['it'],v.get('variant')) for u,v in zip(*arms)) and len(arms[0])==len(arms[1])
        d=np.array([u['side']-v['side'] for u,v in zip(*arms) if u['side'] is not None and v['side'] is not None])
        pairs[phase or 'single_sheet']=dict(compared=len(d),moderate_better=int((d< -1e-6).sum()),tie=int((np.abs(d)<=1e-6).sum()),high_better=int((d>1e-6).sum()),median_moderate_minus_high=float(np.median(d)))
    res=dict(posthoc=True,source_for_optimization='only S13 n28 + new full-size entrant; no target coordinates or starting layout read',target_access='diagnosis only after blind package sealed',arms=by,paired_raw_lp=pairs,gate=GATE,pass_gate=False,scope='not blindly replicated, no other size attempted, no leaderboard result')
    assert all(DD(a['best'])>DD(str(GATE)) for z in by.values() for a in z.values())
    (out/'checks.json').write_text(json.dumps(res,indent=2));print(pairs)
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
