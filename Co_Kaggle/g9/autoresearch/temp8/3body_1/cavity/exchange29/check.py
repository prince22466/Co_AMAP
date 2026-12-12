from fit import *
from transfer_patch import group
def check(src,base,out):
 S=verify(group(src,29),29);si=DD(S['decimal']['side']);gate=DD('5.9404501164')
 baseb=base.read_bytes();p=center(read(base,[29])[29]);bbg=graphs(align(p));og=verify(baseb,29);Dct=json.loads((out/'graph.json').read_text());ts=set(map(tuple,Dct['common']+Dct['add']));recs=[]
 q=constrained(p);ear=align(q);ear[:,:2]+=1e-6;lp=refit(ear,6.8,.4,clearance=2e-8)
 bb=serialize(lp[1]);ck0=verify(bb,29);dc=lp[1].copy();dc[:,:2]*=1+1e-7;bb=serialize(dc);(out/'direct_start.csv').write_bytes(bb);ck=verify(bb,29);assert all(t['reason']=='ok' for t in ck.values())
 direct={'before_guard_v20':ck0,'center_dilation':1e-7,'v20':ck,'graph_changed':len(graphs(align(lp[1]))^bbg)}
 for m in [0,1]:
  raw=json.loads(gzip.decompress((out/f'rows_{m}.json.gz').read_bytes()));arm=json.loads((out/f'arm_{m}.json').read_text());contract=json.loads((out/f'contract_{m}.json').read_text())
  bb=(out/f'best_{m}.csv').read_bytes();assert verify(bb,29)==arm['best'][2] and hashlib.sha256(bb).hexdigest()==arm['best'][3]
  b=(out/f'contract_best_{m}.csv').read_bytes();ck=verify(b,29);assert ck==contract['v20'] and hashlib.sha256(b).hexdigest()==contract['output_sha'] and contract['input_sha']==arm['best'][3] and all(v['reason']=='ok' for v in ck.values())
  z=center(read(out/f'contract_best_{m}.csv',[29])[29]);g=graphs(align(z));inside=sorted(set(e for e in g^bbg if e[1]<29));side=max(DD(t['side']) for t in ck.values())
  delta=np.linalg.norm(z[:,:2]-p[:,:2],axis=1);theta=lambda z:np.degrees((z[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
  directedges=graphs(align(lp[1]));recs.append(dict(arm=m,after_raw_lp_best=min(r['v'] for r in raw if r['v'] is not None),raw_valid_inputs=sum(r['v'] is not None for r in raw),after_raw_lp_gate_count=sum(r['v'] is not None and r['v']<=float(gate) for r in raw),posthoc_nlp_verified_gate_count=sum('polished' in r and DD(r['polished'])<=gate for r in raw),best_primary=arm['best'][0],extra_trial_count=len(contract['rows']),best_role_switch=str(min([DD(str(r['side'])) for r in contract['rows'] if r['a']>=0 and r['side'] is not None])),posthoc_final=str(side),gate_pass=side<=gate,s13_gain=side<si,shortfall=str(side-si),known_recovery_fraction=str((6-side)/(6-si)),source_delta=str(DD(og['decimal']['side'])-side),source_pose_rms=float((delta@delta/len(p))**.5),over_0p1=int(sum(delta>.1)),angle_changes_over_5deg=int(sum(abs(theta(z)-theta(p))>5)),tilted_axis_status_changed=[i for i in range(29) if (abs(theta(p)[i])>5)!=(abs(theta(z)[i])>5)],old_only=sorted(bbg-g),new_only=sorted(g-bbg),target_common=len(g&ts),target_union=len(ts|g),hash=contract['output_sha'],same_as_direct_graph=(directedges==g),v20=ck))
 raw=[json.loads(gzip.decompress((out/f'rows_{m}.json.gz').read_bytes())) for m in [0,1]];d=np.array([t['v']-z['v'] for t,z in zip(*raw) if t['v'] is not None and z['v'] is not None]);r=dict(posthoc_only=True,reference_information_supplied_to_optimizers='Boolean adjacency (including wall identities) only; contracted finalists receive only the prior generated layout.',source_v20=og,reference_v20=S,initial_reference_common=len(bbg&ts),initial_reference_union=len(bbg|ts),simple_unmodified_start=direct,arms=recs,paired_lp=dict(finite=len(d),targeted_better=int(sum(d< -1e-6)),decoy_better=int(sum(d>1e-6)),ties=int(sum(abs(d)<=1e-6)),median_targeted_minus_decoy=float(np.median(d))))
 (out/'checks.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':check(*map(Path,sys.argv[1:4]))
