"""Replay the strongest already-tested relaxation, not another fit; audit retained physical endpoints."""
import sys,json,hashlib,csv,io,itertools,subprocess,tempfile,shutil,os,math
from pathlib import Path
from decode37 import setup,need,certify,metric,linprog,np
from extract import export
D=Path(__file__).resolve().parent
def run(src,full=False):
    data=json.loads((D/'symbol37.json').read_text());
    # Compare serialized JSON to normalize tuple/list differences.
    need(json.loads(json.dumps(export(src)))==data,'discrete graph')
    f,r=[json.loads((D/(p+'37.json')).read_text())for p in ('free','rigid')]
    need(not f['gate_pass'] and not r['gate_pass']and len(f['trials'])==len(r['trials'])==25,'gate')
    need(all(z['lps']==64 and z['legal_raw_bbox']is None for z in f['trials']),'free scope')
    best=min(f['trials'],key=lambda t:t['unbranched_lp_lower'])
    rs=min(r['trials'],key=lambda t:t['hardened_bbox']);n,m,ang,E,O,axes,h,A,b,eq,be=setup(data,best['angle_degrees'],False);c=np.zeros(m);c[-1]=1
    sol=linprog(c,A_ub=A,b_ub=b,bounds=[(-1,15)]*(m-1)+[(math.sqrt(n),12)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':1.})
    need(sol.success and abs(sol.fun-best['unbranched_lp_lower'])<1e-10,'relaxed endpoint')
    p=np.einsum('ijk,k->ij',E,sol.x)+O;diff=p[None,:,:]-p[:,None,:];proj=np.einsum('ijkm,ijm->ijk',axes,diff);margin=(abs(proj)-h).max(axis=2);con={tuple(sorted([i,j]))for i,j,_,_ in data['signed_incidence']}
    overlaps=sorted((float(margin[i,j]),i,j)for i,j in itertools.combinations(range(37),2)if margin[i,j]<-1e-8)
    need(all((i,j)not in con for _,i,j in overlaps),'encoded pair conflict')
    past=[(float(sig*proj[i,j,k]-h[i,j,k]),i,j)for i,j,k,sig in data['signed_incidence']];raw=[dict(id=i,n=n,square_id=i,x=format(pp[0],'.17g'),y=format(pp[1],'.17g'),angle=format(ang[i],'.17g'))for i,pp in enumerate(p)]
    raw_metric=metric(37,raw);need(raw_metric[2] is None,'unverified raw unexpectedly accepted')
    with (D/'rigid37.csv').open()as file:cert,_=certify(list(csv.DictReader(file)))
    need(cert==r['best_verified_routes'],'real routes')
    if full:
        with tempfile.TemporaryDirectory()as tm:
            tmp=Path(tm);shutil.copy(D/'decode37.py',tmp);shutil.copy(D/'symbol37.json',tmp)
            for x in ('free','rigid'):
                b=subprocess.check_output([sys.executable,str(tmp/'decode37.py'),x],cwd=tmp)
                need(b==(D/(x+'37.json')).read_bytes(),'search replay')
                need((tmp/(x+'37.csv')).exists()==(D/(x+'37.csv')).exists(),'unexpected candidate')
                if (tmp/(x+'37.csv')).exists():need((tmp/(x+'37.csv')).read_bytes()==(D/(x+'37.csv')).read_bytes(),'physical output changed')
    return dict(control_width_gate=6.605,free_angle_trials=25,free_branch_lp_calls=sum(a['lps']for a in f['trials']),raw_free_poses_accepted=0,free_relaxation=dict(angle=best['angle_degrees'],width=best['unbranched_lp_lower'],unencoded_overlapping_pairs=overlaps,formerly_contacting_edges_now_slack_over_001=sum(g>.01 for g,_,_ in past),maximum_now_slack=sorted(past)[-1],raw_v20=raw_metric),rigid_angle_trials=25,rigid_branch_lp_calls=sum(a['lps']for a in r['trials']),rigid_legal_endpoints=sum(a['legal_raw_bbox'] is not None for a in r['trials']),rigid_best_pre_hardening=rs['legal_raw_bbox'],rigid_best_three_route=cert,source_n37_verbatim_accepted_side='6.5986196092443654',stage2_launched=False,score_offers=0)
if __name__=='__main__':print(json.dumps(run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='rebuild'),indent=2))

