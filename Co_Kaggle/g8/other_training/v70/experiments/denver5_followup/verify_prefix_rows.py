"""Independent action/score/room audit of the strict and rejoin prefix receipts."""
from pathlib import Path
import csv,gzip,hashlib,json,math,sys
from statistics import mean

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
    with gzip.open(p,"rt") as f:return [json.loads(x) for x in f]
def verify(root,native_denver,native_atlanta):
    d=load(native_denver/'receipt.json'); a=load(native_atlanta/'receipt.json')
    with gzip.open(native_denver/'trace.csv.gz','rt') as f:legacy=list(csv.DictReader(f))
    out={}
    for arm,pin in [('strict_precharge','8acf2b769652a2182de2dcb80fb74941d70a494bd943514b649614754142972e'),('rejoin','69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1')]:
        for tag,n,base,orig in [('atlanta-1152',1152,a,native_atlanta),('denver-4370',4370,d,native_denver)]:
            p=root/arm/tag;q=load(p/'receipt.json')
            actions=load(p/'actions.json'); rr=rows(p/'trace.jsonl.gz')
            assert len(actions)==len(rr)==q['steps']==n and q['notebook_sha']==pin
            assert digest(''.join(actions))==q['actions'] and q['cmp_receipt_sha']==sha(orig/'receipt.json')
            expected=load(orig/'actions.json') if tag.startswith('atlanta') else [r['action_sha256'] for r in legacy[:n]]
            assert len(expected)==n and all(r['step']==i for i,r in enumerate(rr))
            flags=[x==y for x,y in zip(actions,expected,strict=True)]
            assert flags==[r['native_action_match'] for r in rr]
            assert sum(flags)==q['original_action_matches']
            assert next((i for i,x in enumerate(flags) if not x),None)==q['first_action_divergence']
            vals=[mean(r['weighted_parts'][i] for r in rr) for i in range(3)]
            assert all(math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12) for x,y in zip(vals,q['weighted_parts']))
            assert math.isclose(sum(vals),q['loss'],rel_tol=1e-10,abs_tol=1e-12)
            for k,selected in [('whole',rr),('opening',[r for r in rr if r['opening']])]:
                result=[sum(r['rooms'][i] for r in selected) for i in (0,1)]+[max([0.]+[r['rooms'][i] for r in selected]) for i in (2,3)]
                assert result==q['tail'][k],(arm,tag,k,result,q['tail'][k])
            if tag.startswith('atlanta'):
                assert q['occ']==base['occ'] and q['cfg_sha']==base['config_sha']
            else:
                assert q['cfg_sha']==base['input_sha256']['smart_buildings/training_scenarios/building_train_5/denver_3/config.gin']
                assert all(x['stamp']==y['utc_end'] and bool(x['opening'])==bool(int(y['opening_hour'])) for x,y in zip(rr,legacy[:n],strict=True))
                equal=sum(all(x['weighted_parts'][j]==float(y[k]) for j,k in enumerate(('comfort','energy','carbon'))) for x,y in zip(rr,legacy[:n],strict=True))
                assert equal==q['baseline_reward_matches']
            if arm=='strict_precharge':
                assert all(flags) and q['hold_steps']==0
                if tag.startswith('atlanta'):
                    assert q['loss']==base['loss_mean'] and q['meters']==base['meters'] and q['end_inventory']==base['end_inventory']
                else:
                    assert equal==n
            else:
                strict=load(root/'strict_precharge'/tag/'receipt.json')
                assert q['occ']==strict['occ'] and q['weighted_parts'][0]==strict['weighted_parts'][0]
                assert q['end_inventory']==strict['end_inventory'] and q['tail']==strict['tail']
                assert q['by_room']==strict['by_room'] and q['by_room_opening']==strict['by_room_opening']
                assert q['actual_service_gap_steps']==q['unverified_gap_steps']==q['inverse_compensation_steps']==0
            out[f'{arm}/{tag}']={'rows':n,'native_action_matches':sum(flags),'source_sha256':pin,
                'score_terms_and_action_hash_reconciled':True,'room_tails_reconciled':True,
                'strict_noop':arm=='strict_precharge' and all(flags),'trace_sha256':sha(p/'trace.jsonl.gz')}
    return out

if __name__=="__main__":
    root,denver,atlanta=map(Path,sys.argv[1:])
    print(json.dumps(verify(root,denver,atlanta),indent=2,sort_keys=True))
