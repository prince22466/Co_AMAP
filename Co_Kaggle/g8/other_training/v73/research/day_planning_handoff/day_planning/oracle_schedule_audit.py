"""FIT-only retrospective oracle schedule support; not an action policy."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from collections import Counter

def main(index,output):
    p=Path(index); reg=json.loads(p.read_text()); rows=[]
    for r in reg['records']:
        sc=r['scenario']; assert sc['split']=='train'; assert r['notebook_sha256']=='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
        npz=p.parent/r['relative_npz']; assert hashlib.sha256(npz.read_bytes()).hexdigest()==r['data_sha256']
        with np.load(npz,allow_pickle=False) as f:
            time=f['decision_time'].astype('datetime64[m]'); day=time.astype('datetime64[D]'); counts=f['count_now']; sched=f['raw_schedule'][:,0].astype(bool); vac=f['native_vacant']
            assert np.array_equal(f['count_action'][:-2],counts[2:])
            assert np.array_equal(counts.sum(axis=1),f['global_X'][:,list(f['global_feature_names']).index('headcount_gateway')])
            c=Counter(); spread=[]; late=[]
            for d in np.unique(day):
                ii=np.flatnonzero(day==d)
                if len(ii)!=288 or (time[ii[-1]]-time[ii[0]])!=np.timedelta64(1435,'m') or not np.all(np.diff(time[ii])==np.timedelta64(5,'m')):continue
                occ=counts[ii]>0
                bldg=occ.any(axis=1)
                if not bldg.any():continue
                c['occupied_days']+=1
                c['room_days']+=occ.shape[1]
                first_build=np.argmax(bldg); first_room=np.flatnonzero(occ.any(axis=0)); starts=[]
                for j in range(occ.shape[1]):
                    if not occ[:,j].any(): c['never_present_room_days']+=1; continue
                    inds=np.flatnonzero(occ[:,j]); starts.append(inds[0]); delay=(inds[0]-first_build)*5; late.append(delay)
                    c['active_room_days']+=1; c['first_arrival_30m_later']+=delay>=30; c['first_arrival_60m_later']+=delay>=60
                    c['reopenings_after_60m']+=int((np.diff(inds)>=13).sum())
                spread.append(5*(max(starts)-min(starts))); c['active_days_arrivals_spread_60m']+=spread[-1]>=60
                in_service=sched[ii]
                c['scheduled_room_ticks']+=int(in_service.sum()*occ.shape[1]);c['scheduled_vacancies']+=int((in_service[:,None] & ~occ).sum())
                c['scheduled_vacant_native_not_vacant']+=int((in_service[:,None] & ~occ & ~vac[ii]).sum())
            rows.append(dict(case=sc['id'],climate=sc['climate'],**{k:int(v) for k,v in c.items()},first_arrival_spread_median_minutes=float(np.median(spread)),first_arrival_delay_median_minutes=float(np.median(late))))
    totals=Counter()
    for row in rows:
        totals.update({k:v for k,v in row.items() if isinstance(v,int)})
    out=dict(scope='Nine existing corrected V71 generated FIT episodes, complete local days with nonzero building occupancy only. True room occupancy is offline oracle ground truth, not a deployable live signal. Native vacancy comparisons retrospective same decision-time labels; not estimates of avoidable energy or causal controller gain.',cases=rows,totals=dict(totals))
    Path(output).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['totals'],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index');p.add_argument('output');a=p.parse_args();main(a.index,a.output)
