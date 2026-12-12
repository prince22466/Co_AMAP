"""Replay the SAT of restored archives and thin entry stages independently via polygon vertices."""
import json,sys
import numpy as np
from pathlib import Path
from .dislocate import ROOT,SRC,read,hsh,chords,js,W
from .wall_barrier import certify

def poly_sat(p,sides,L):
    corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*.5
    u=np.stack((np.cos(p[:,2]),np.sin(p[:,2])),axis=1)
    v=u[:,::-1]*[-1,1]
    axes=np.stack((u,v),axis=1)
    pts=p[:,None,:2]+(corners[None,:,:]*sides[:,None,:])@axes
    i,j=np.triu_indices(56,1)
    T=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    a=pts[i]@T;b=pts[j]@T
    sep=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    assert len(sep)==1540
    return dict(sat=sep.min(),wall=L/2-abs(pts).max())

def bound(p):
    d=np.c_[4+p[:,:2],4-p[:,:2]]
    return max(0.,1.14-float(np.sort(d,axis=0)[7].min()))

def main():
    D=Path(sys.argv[1])
    Q=json.loads((D/'receipt.json').read_text())
    F=json.loads((D/'four_route_audit.json').read_text())
    assert Q['done'] and F['receipt_sha256']==hsh(D/'receipt.json')
    assert Q['spec_sha256']==hsh(ROOT/'prereg.json')
    assert len(F['csv'])==32
    assert certify()==json.loads((ROOT/'wall_certificate.json').read_text())
    R=json.loads((D/'rank.json').read_text())
    leaders=[]
    for t in R['archives']:
        p,L=read(SRC/t['file'])
        leaders.append(dict(file=t['file'],wall_bound=bound(p),original=t['motion']['lower'],
                   unit_chords=[u['blockers'] for u in t['chords']]))
    summary=[]
    for arm in [0,1]:
        rec=[t for t in Q['records'] if t['arm']==arm]
        thin=[]
        final=[]
        for t in rec:
            p=np.array(t['initial_thin_pose'])
            dims=np.ones((56,2));dims[t['thin_labels'],arm]=.35
            geom=poly_sat(p,dims,W)
            thin.append(dict(index=t['case'],**geom,
                virtual_clear=all(chords(p,a)['blockers']==0 for a in range(2)),
                legal_proxy=min(geom.values())>0))
            for stage in ['restored','polish']:
                u=t[stage];p,L=read(D/u['csv'])
                cert=F['csv'][u['csv']]
                assert cert['sha256']==hsh(D/u['csv'])==u['sha256']
                assert len(cert['verdict'])==4 and cert['n']==56
                score_width=max(float(z['side']) for z in cert['verdict'].values())
                assert abs(L-score_width)<1e-10
                g=poly_sat(p,np.ones((56,2)),score_width)
                assert g['sat']>0 and g['wall']>=-5.e-13
                blocks=[chords(p,a)['blockers'] for a in range(2)]
                final.append(dict(stage=stage,index=t['case'],**g,width=score_width,
                     wall_bound=bound(p),unit_blockers=blocks,
                     strongest_full_chord=max(v['explicit_polygon_load'] for v in u['polygon_peaks'])))
        polished=[t for t in final if t['stage']=='polish']
        summary.append(dict(arm=['transverse','parallel'][arm],
             thin_legal_and_virtual_clear=sum(x['legal_proxy'] and x['virtual_clear'] for x in thin),
             by_width_legal_virtual_clear=[sum(min(k['sat_min'],k['box_clearance'])>0 and not any(b['blockers'] for b in k['virtual_unit_blockers']) for k in (t['log'][i] for t in rec)) for i in range(8)],
             best_raw=min(x['width'] for x in final if x['stage']=='restored'),
             best=min(x['width'] for x in final),
             exact_sub8=sum(x['width']<8. for x in final),
             polished_with_chord=sum(sum(x['unit_blockers'])>0 for x in polished),
             max_polished_wall_lower=max(x['wall_bound'] for x in polished),
             polished_chord_counts=[x['unit_blockers'] for x in polished],thin=thin,final=final))
    js(D/'summary.json',dict(leaders=leaders,arms=summary))
    print(leaders)
    print([{k:v for k,v in x.items() if k not in ('thin','final')} for x in summary])
if __name__=='__main__':main()

