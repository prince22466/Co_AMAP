"""Recompute score, safety summary, action and reward hashes from a completed trace.

The native online meter and per-room occupancy-path hashes are intentionally
kept in the receipt. Aggregate trace rows alone cannot reconstruct either.
"""
import argparse, csv, gzip, hashlib, json, math, struct
from datetime import datetime
from pathlib import Path
def check(ok,msg):
    if not ok: raise ValueError(msg)
def audit(path):
    r=json.loads(path.read_text()); n=0; delta=[]; acc=[0.,0.,0.,0.]; a=hashlib.sha256(); w=hashlib.sha256(); ph=hashlib.sha256(); previous=None
    def fresh():return dict(occupied_room_steps=0,cold=0,hot=0,worst_cold_K=0.,worst_hot_K=0.)
    safety={'all':fresh(),'opening_hour':fresh()}
    trace=path.parent/'trace.csv.gz'
    with gzip.open(trace,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):ph.update(chunk)
    with gzip.open(trace,'rt') as f:
        for e in csv.DictReader(f):
            check(int(e['step'])==n,'non-sequential trace'); ah=bytes.fromhex(e['action_sha256']); check(len(ah)==32,'bad action digest'); a.update(ah)
            vals=[float(e[k]) for k in ('reward','energy','carbon','comfort')]
            check(all(math.isfinite(x) for x in vals) and math.isclose(-vals[0],sum(vals[1:]),abs_tol=1e-8,rel_tol=1e-7),'bad row decomposition')
            for j,x in enumerate(vals): acc[j]+=x
            w.update(struct.pack('!dddd',*vals)); n+=1
            stamp=datetime.fromisoformat(e['utc_end'].replace('Z','+00:00'))
            if previous is not None: check((stamp-previous).total_seconds()==300,'not 5-min UTC steps')
            previous=stamp
            o,c,h=(int(e[k]) for k in ('occupied_rooms','cold','hot')); wc,wh=(float(e[k]) for k in ('worst_cold_K','worst_hot_K'))
            oh=int(e['opening_hour'])
            check(o>=c+h>=0 and min(c,h,wc,wh)>=0 and oh in (0,1),'invalid safety data')
            for p in (['all','opening_hour'] if oh else ['all']):
                d=safety[p]; d['occupied_room_steps']+=o;d['cold']+=c;d['hot']+=h;d['worst_cold_K']=max(wc,d['worst_cold_K']);d['worst_hot_K']=max(wh,d['worst_hot_K'])
    check(n==r['steps'] and n>0,'wrong row count')
    check(a.hexdigest()==r['action_sha256'] and w.hexdigest()==r['reward_sha256'],'trace digest mismatch')
    check(safety==r['room_safety'],'safety summary mismatch')
    for j,k in enumerate(('mean_reward','energy','carbon','comfort')):
        check(math.isclose(acc[j]/n,r[k],rel_tol=1e-15,abs_tol=1e-15),'receipt mismatch: '+k)
    check(abs(r['mean_reward'])==r['loss'],'score mismatch')
    # Both source totals are reported by the independent native meter.
    check(math.isclose(r['total_raw_kwh'],r['kwh']['electric_total']+r['kwh']['gas_boiler'],abs_tol=1e-12,rel_tol=1e-12),'raw sum mismatch')
    return {'recomputed_trace_rows':n,'uncompressed_trace_sha256':ph.hexdigest(),'trace_totals_match':True,'action_and_reward_hash_match':True,'safety_summary_matches':True}
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('receipt',type=Path);print(json.dumps(audit(a.parse_args().receipt),indent=2))
