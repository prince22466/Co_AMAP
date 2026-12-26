"""Reproduce the comfort cost budget by minute-within-opening and heating/cooling sign. Only aggregate outputs."""
from pathlib import Path
import numpy as np, json, glob, argparse, collections
def run(ref,private_npz):
    with np.load(private_npz,allow_pickle=False) as f:
        n,T,lo,hi=f['rooms'].transpose(2,0,1)
    # Pinned FIT configs all set official normalized weight .6, shortfall knee 5 K, max/min=300/0.
    cold=np.maximum(0,lo-T);hot=np.maximum(0,T-hi); dev=np.maximum(cold,hot)/5
    shortfall=np.where(dev<=1,dev,1+(dev-1)**2);occ=n.sum(axis=1,keepdims=True)
    rr=.6*n/np.maximum(occ,1e-12)*shortfall
    met=ref['metrics'];assert np.isclose(rr.sum()/len(rr),met['comfort'],atol=1e-9,rtol=1e-6),(rr.sum()/len(rr),met['comfort'])
    idx=np.ones(len(rr),int)*-1
    for op in met['opening_windows']:idx[op['start_step']:op['start_step']+op['actual_steps_recorded']]=np.arange(op['actual_steps_recorded'])
    den=len(rr);out={}
    for msk,key in [(idx==0,'first_tick'),((idx>=0)&(idx<3),'first_15m'),((idx>=3)&(idx<6),'next_15m'),((idx>=6)&(idx<12),'second_half_hour'),(idx<0,'outside_opening_hour'),(idx>=0,'opening_hour')]:
        v=rr[msk];h=hot[msk]>0;ct=n[msk];occ=ct>0;tot=ct.sum(axis=1)
        nroom=occ.sum(axis=1)
        out[key]=dict(cold_loss_sum=float(v[~h].sum()),hot_loss_sum=float(v[h].sum()),single_room_active_loss_sum=float(v[nroom==1].sum()),single_person_building_loss_sum=float(v[tot==1].sum()),occupied_ticks=int(sum(tot>0)),single_room_occupied_ticks=int(sum(nroom==1)),active_excursion_ticks=int(sum(v.sum(axis=1)>0)))
    for ordinal,op in enumerate(met['opening_windows'],1):
        m=np.arange(len(rr));msk=(m>=op['start_step'])&(m<op['start_step']+op['actual_steps_recorded']);v=rr[msk];h=hot[msk]>0;ct=n[msk];nr=(ct>0).sum(axis=1);tot=ct.sum(axis=1)
        out['opening_ordinal_'+str(ordinal)]=dict(cold_loss_sum=float(v[~h].sum()),hot_loss_sum=float(v[h].sum()),single_room_active_loss_sum=float(v[nr==1].sum()),single_person_building_loss_sum=float(v[tot==1].sum()),occupied_ticks=int(sum(tot>0)),single_room_occupied_ticks=int(sum(nr==1)),active_excursion_ticks=int(sum(v.sum(axis=1)>0)))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,nargs='+');p.add_argument('--out',type=Path);a=p.parse_args()
    res={}
    for path in a.reference:
        ref=json.loads(path.read_text());res[ref['case']]=run(ref,path.with_suffix('.private-npz.npz'))
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
