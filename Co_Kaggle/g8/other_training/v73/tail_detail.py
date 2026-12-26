"""Exact material tail aggregation from the preserved first pilot."""
import math
import numpy as np
import v73_metrics as M
def detail(base,cand,I,which):
    # Identical actual occupancy; official score comfort bounds unchanged.
    B=base[I];C=cand[I];sel=B[:,:,0]>0
    low=B[:,:,2];high=B[:,:,3];bt=B[:,:,1];ct=C[:,:,1]
    if which=='cold':
        v0=np.maximum(0.,low-bt);v1=np.maximum(0.,low-ct)
    elif which=='hot':
        v0=np.maximum(0.,bt-high);v1=np.maximum(0.,ct-high)
    else:
        v0=np.maximum(0.,np.maximum(low-bt,bt-high));v1=np.maximum(0.,np.maximum(low-ct,ct-high))
    old=v0[sel];new=v1[sel];delta=new-old
    ulp=np.maximum(np.abs(np.spacing(bt.astype(np.float32))),np.abs(np.spacing(ct.astype(np.float32))))[sel]
    occ=B[:,:,0][sel]
    return dict(n=int(len(old)),native_violation_steps=int(np.sum(old>0.)),candidate_violation_steps=int(np.sum(new>0.)),
        worsened=int(np.sum(delta>0.)),improved=int(np.sum(delta<0.)),
        newly_violated=int(np.sum((old==0.)&(new>0.))),cleared=int(np.sum((old>0.)&(new==0.))),
        positive_le_1_temperature_ULP=int(np.sum((delta>0.)&(delta<=ulp))),
        positive_le_0p005_K=int(np.sum((delta>0.)&(delta<=.005))),
        worsened_gt_0p05_K=int(np.sum(delta>.05)),worsened_gt_0p1_K=int(np.sum(delta>.1)),
        worsened_gt_0p5_K=int(np.sum(delta>.5)),worsened_gt_1_K=int(np.sum(delta>1.)),
        improved_gt_0p05_K=int(np.sum(delta<-.05)),improved_gt_0p1_K=int(np.sum(delta<-.1)),
        improved_gt_0p5_K=int(np.sum(delta<-.5)),improved_gt_1_K=int(np.sum(delta<-1.)),
        maximum_increase_K=float(max(0.,delta.max())) if len(delta) else 0.,
        worst_native_deviation_K=float(old.max()) if len(old) else 0.,
        worst_candidate_deviation_K=float(new.max()) if len(new) else 0.,
        native_degree_minutes=float(old.sum()*5.),candidate_degree_minutes=float(new.sum()*5.),
        native_person_degree_minutes=float((old*occ).sum()*5.),candidate_person_degree_minutes=float((new*occ).sum()*5.),
        native_gt_2_K=int(np.sum(old>2.)),candidate_gt_2_K=int(np.sum(new>2.)),
        native_gt_5_K=int(np.sum(old>5.)),candidate_gt_5_K=int(np.sum(new>5.)),
        new_crossing_gt_2_K=int(np.sum((old<=2.)&(new>2.))),new_crossing_gt_5_K=int(np.sum((old<=5.)&(new>5.))))

def verify_tail_metric(q,m):
    checks={'cold_steps':q['cold']['candidate_violation_steps'],'hot_steps':q['hot']['candidate_violation_steps'],
            'over_2K':q['absolute']['candidate_gt_2_K'],'over_5K':q['absolute']['candidate_gt_5_K'],
            'worst_hot_K':q['hot']['worst_candidate_deviation_K'],'worst_cold_K':q['cold']['worst_candidate_deviation_K'],
            'degree_minutes':q['absolute']['candidate_degree_minutes'],
            'person_degree_minutes':q['absolute']['candidate_person_degree_minutes']}
    M.ensure(all(math.isclose(float(v),float(m[k]),abs_tol=1.e-8,rel_tol=0.) for k,v in checks.items()),
             'actual room outcome recalc differs from original tails')

