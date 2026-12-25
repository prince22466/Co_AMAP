"""Shared count metrics from original frozen evaluation; offline labels only."""
import numpy as np
AGE=('all','day0','day1','day2-4','day5-9','day10+')
COVER=(.05,.10,.20)

def masks(age):
    return {'all':np.ones_like(age,bool),'day0':age==0,'day1':age==1,'day2-4':(age>=2)&(age<=4),'day5-9':(age>=5)&(age<=9),'day10+':age>=10}
def measure(e,r,b):
    y=e['now'].astype(int);T,R=y.shape;h=e['head'];p=r['p'];map0=r['map'];c=np.arange(p.shape[-1]);mean=p@c
    cdf=np.cumsum(p,axis=-1);median=(cdf<.5).sum(-1);rps=((cdf[...,:-1]-(y[...,None]<=c[:-1]))**2).sum(-1)
    mel=np.abs(mean-y);dal=np.abs(map0-y);medal=np.abs(median-y);correct=map0==y;positive=y>0;vacant=~positive;mp=map0==0
    same=np.r_[False,np.isfinite(h[1:])&np.isfinite(h[:-1])&(h[1:]==h[:-1])&(h[1:]>0)]
    delta=np.vstack([np.zeros((1,R),int),np.diff(y,axis=0)]);dm=np.vstack([np.zeros((1,R),int),np.diff(map0,axis=0)])
    true_move=same&(delta!=0).any(1);pred_move=same&(dm!=0).any(1);move_room=same[:,None]&(delta!=0);no_move=same&~true_move
    out={}
    for st,ms in masks(b['seen']).items():
        mm=np.broadcast_to(ms[:,None],(T,R));gm=mm&e['gate'][:,None];native=e['native'][gm];n=int(native.sum());rank=np.argsort(-p[...,0][gm],kind='stable')[:n];truth=vacant[gm]
        hp=mm&(h>0)[:,None];ix=np.argsort(-p[...,0][hp],kind='stable');tr=vacant[hp]
        known=r['known']&ms
        d=dict(room_ticks=int(mm.sum()),decisions=int(ms.sum()),map_abs=float(dal[mm].sum()),mean_abs=float(mel[mm].sum()),median_abs=float(medal[mm].sum()),map_exact=int(correct[mm].sum()),rps_sum=float(rps[mm].sum()),
            positive_ticks=int((mm&positive).sum()),positive_map_abs=float(dal[mm&positive].sum()),positive_mean_abs=float(mel[mm&positive].sum()),positive_map_exact=int(correct[mm&positive].sum()),
            positive_head_ticks=int(hp.sum()),positive_head_map_exact=int(correct[hp].sum()),positive_head_map_abs=float(dal[hp].sum()),positive_head_rps_sum=float(rps[hp].sum()),
            exact_assignment_ticks=int((correct.all(1)&ms).sum()),known_totals=int(known.sum()),map_sum_exact=int(((map0.sum(1)==h)&known).sum()),mean_sum_error=float(np.abs(mean.sum(1)[known]-h[known]).sum()),
            overflow_ticks=int((r['overflow']&ms).sum()),bad_prior_ticks=int((r['bad_prior']&ms).sum()),
            native_calls=n,native_true=int(truth[native].sum()),native_matched_true=int(truth[rank].sum()),native_gate_room_ticks=int(gm.sum()),
            map_vacancy_calls=int((mm&mp).sum()),map_vacancy_true=int((mm&mp&vacant).sum()),true_vacancy=int((mm&vacant).sum()),
            same_positive_total_ticks=int((ms&same).sum()),transfer_ticks=int((ms&true_move).sum()),transfer_predicted=int((ms&pred_move).sum()),transfer_detected=int((ms&pred_move&true_move).sum()),no_transfer_ticks=int((ms&no_move).sum()),false_transfer_ticks=int((ms&no_move&pred_move).sum()),
            changed_room_ticks=int((mm&move_room).sum()),changed_room_detected=int((mm&move_room&(dm!=0)).sum()),changed_room_direction=int((mm&move_room&(np.sign(dm)==np.sign(delta))).sum()),changed_room_map_abs=float(dal[mm&move_room].sum()))
        for f in COVER:
            nn=int(np.floor(f*len(ix)));d[f'{f}_calls']=nn;d[f'{f}_true']=int(tr[ix[:nn]].sum())
        out[st]=d
    return out
