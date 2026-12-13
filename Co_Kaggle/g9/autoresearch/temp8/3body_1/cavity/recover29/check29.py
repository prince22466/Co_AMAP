"""Blind exact-byte replay using the n28-only reader and newly generated witnesses."""
from continue29 import *
import gzip
def run(src,out):
    donor,b=read28(src);reg=json.loads((out/'registration.json').read_text())
    assert hashlib.sha256(b).hexdigest()==reg['source_group_sha256']
    d=donor.copy();d[:,:2]-=d[:,:2].mean(0);rows=[]
    for phase,files,data in [('symmetry','best_','arm_'),('release','continue_best_','continued_'),('staircase','stair_best_','stair_')]:
        for arm in [0,1]:
            bb=(out/f'{files}{arm}.csv').read_bytes();ck=verify(bb,29)
            assert all(t['reason']=='ok' for t in ck.values());side=max(DD(t['side']) for t in ck.values())
            fn=out/f'{data}{arm}.json.gz'
            r=json.loads(gzip.decompress(fn.read_bytes())) if fn.exists() else json.loads((out/f'{data}{arm}.json').read_text())
            rec=r['best'][0] if phase=='symmetry' else r['best'][2]
            expected=rec['v20'] if phase=='symmetry' else rec
            assert expected==ck
            if phase=='symmetry':evals=sum(s['evals'] for t in r['rows'] for s in t['stages'])
            elif phase=='release':evals=sum(s[0] for t in r['rows'] for s in t['stages'])
            else:evals=sum(s[0] for t in r['rows'] for s in t)
            q=read_pose(bb);qd=q[:28,:].copy();qd[:,:2]-=qd[:,:2].mean(0)
            Dm=cdist(d[:,:2],qd[:,:2]);i,j=linear_sum_assignment(Dm);a=np.abs((d[i,2]-qd[j,2]+np.pi/4)%(np.pi/2)-np.pi/4)
            rows.append(dict(phase=phase,objective='area' if arm else 'SAT',starts=len(r['rows']),evals=evals,source='n28 only',sha256=hashlib.sha256(bb).hexdigest(),side=str(side),pinned_v20=ck,passes=side<=DD(str(GATE)),center_rms=float((Dm[i,j]**2).mean()**.5),matched_centers_ge_0p1=int((Dm[i,j]>=.1).sum()),matched_angles_ge_2deg=int((a>=np.deg2rad(2)).sum())))
    best=min(rows,key=lambda x:DD(x['side']));L=DD(best['side']);goal=DD(str(GATE))
    results=dict(arms=rows,best=best,threshold=str(goal),difference_to_threshold=str(L-goal),fraction_known_subgrid_recovered=str((DD(6)-L)*DD('.9')/(DD(6)-goal)),gate_met=best['passes'],target_poses_or_descriptions_accessed=False)
    (out/'checks.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in results.items() if k!='arms'},indent=2))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
