#!/usr/bin/env python3
"""Independent V71 checks: no simulator reset/step or training; no label reads.

Uses exactly two pinned storage sources, the organizer's native normalizer and
protobuf, and six *old, exposed* V70 stock sensor-feature arrays (not V72 data).
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

OPT_SHA = '5be3c276674999781bb67610f5cb754126b21dfff15870724d0304378fac317c'
CTX_SHA = 'a9ac8429925c1812e786496a9781df16168a2b0e4b386a3ca31231add909a4fd'
OPT_NB_SHA = 'e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
CTX_NB_SHA = 'cc6026cd861fc5084a48f62ec509e2b215e9fd410935109d05548a7ffd5fa6e9'
INDEX_SHA = '31cfd2fbfd81d190f0b49d9d5b0f9df7d8f524939dd18a9d47191ee46994bf1c'
NORMALIZER_SHA = '5dca1377c45d069a6667d708081fe3a8357b6029e81f01c002295b6ecb4e4885'
PROTO_SHA = '2e55db84c4ac0852b81d8f3d022d1941d3f3444bcfbca6848e6728bcaba97e11'
ALLOWLIST = {
    'train-building_train_1_fairbanks_1': '6b7cfbf67588338e2655c40c142ec06465fff51c3285b1e50aef49aa0f143620',
    'train-building_train_2_phoenix_6': 'dadd5fba0d6b14925f018eca5c837bf5131ee5d24eab2fec15dc97822f65e30b',
    'validation-building_train_4_phoenix_8': 'c583a2a9410389d47a81c06a1ff77bfc2fbe7f5b63a6a14d165cde1a5fb66be0',
    'train-building_train_2_fairbanks_2': 'c82091b9ec86680592ee78fd23368e06339754a49d52d9af6a2a007d05d71769',
    'train-building_train_1_phoenix_5': '7b0a87d914500c332d4f1374fc749178b174a313606a0c31dfcdfaa450832d35',
    'validation-building_train_4_fairbanks_4': '4b23a6c8702001f130cc04fe6be8806d5662467edad5224fc954e404d3320c42',
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def pinned(path, expected):
    got=sha(path)
    if got!=expected: raise ValueError(f'SHA mismatch: {path} {got}, expected {expected}')
    return got

def source_function(path, name, class_name=None):
    """Compile only the audited method instead of importing controller/gateway."""
    parsed=ast.parse(path.read_text())
    nodes=parsed.body if class_name is None else next(n.body for n in parsed.body if isinstance(n,ast.ClassDef) and n.name==class_name)
    node=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
    ns={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]

def native_audit(opt, data):
    pinned(opt,OPT_SHA)
    normalizer_path=data/'smart_buildings/smart_control/utils/bounded_action_normalizer.py'
    proto_path=data/'smart_buildings/smart_control/proto/smart_control_building.proto'
    pinned(normalizer_path,NORMALIZER_SHA);pinned(proto_path,PROTO_SHA)
    # Organizer imports from this package; compiled pb2 is from same public source.
    sys.path.insert(0,str(data))
    from smart_buildings.smart_control.utils.bounded_action_normalizer import BoundedActionNormalizer
    from smart_buildings.smart_control.proto import smart_control_building_pb2 as pb
    assert pb.SingleActionRequest.DESCRIPTOR.fields_by_name['continuous_value'].type==2 # protobuf FLOAT
    candidate=source_function(opt,'_v71_native')
    # 10001-point deterministic grid plus both immediately interior f32 endpoints.
    vals=np.concatenate((np.linspace(-1.,1.,10001,dtype=np.float32),np.array([np.nextafter(np.float32(-1.),np.float32(0.)),np.nextafter(np.float32(1.),np.float32(0.))],dtype=np.float32)))
    reports=[]
    for lo,hi in [(310.,350.),(0.,20.),(0.,1.),(285.,305.)]:
        norm=BoundedActionNormalizer(lo,hi,-1.,1.)
        got=np.asarray([candidate(v,lo,hi) for v in vals],dtype=np.float32)
        official=[]
        for v in vals:
            request=pb.SingleActionRequest(device_id='synthetic_device',setpoint_name='synthetic_setpoint',continuous_value=float(norm.setpoint_value(v)))
            official.append(pb.SingleActionRequest.FromString(request.SerializeToString()).continuous_value)
        official=np.asarray(official,dtype=np.float32)
        equal=bool(np.array_equal(got.view(np.uint32),official.view(np.uint32)))
        reports.append(dict(native_bounds=[lo,hi],n=len(vals),bit_exact=equal,max_abs_difference=float(np.max(np.abs(got.astype(float)-official.astype(float))))))
        assert equal, (lo,hi,reports[-1])
    return dict(candidate_source_sha256=OPT_SHA, notebook_pin=OPT_NB_SHA, organizer_normalizer_sha256=NORMALIZER_SHA, proto_definition_sha256=PROTO_SHA, compiled_pb2_sha256=sha(pb.__file__), numpy_version=np.__version__, ranges=reports, comparisons=4*len(vals), input_grid='10001-point normalized float32 [-1,1] grid + immediate inward float32 neighbors of endpoints, no simulation')

def contextual_defect(ctx):
    pinned(ctx,CTX_SHA)
    method=source_function(ctx,'_profile_support',class_name='V71TankSafety')
    room=SimpleNamespace(comfort=(294.,297.))
    result=[]
    for now,idle,sigma in [(294.03,294.03,.005),(294.012,294.012,.005),(296.988,296.988,.005),(294.012,296.988,.005)]:
        g=SimpleNamespace(CAL_TICKS=288, cal_return_errors=[.10]*288, cal_bounds=[(285.,300.)]*288, cal_room_errors=[np.array([sigma])]*288, S_LO=150., S_HI=305., LOW=310., PRIOR_RETURN_ERR=.60,max_empirical_support_K=0.)
        actor=SimpleNamespace(response=SimpleNamespace(material_forecast=(np.array([now]),np.array([idle])),sigma=np.array([sigma])),max_step0_dev=.12,base_margin=.018)
        profile=method(g,room,actor)
        direction=int(g._room_direction[0])
        up=297-max(now,idle)-sigma;down=min(now,idle)-294-sigma
        low_risk=down<=actor.base_margin;high_risk=up<=actor.base_margin
        corrected=max(0.,min(actor.max_step0_dev,0. if low_risk and high_risk else up if direction>0 else down if direction<0 else min(up,down)))
        result.append(dict(predicted_current_K=now,predicted_idle_K=idle,empirical_error_K=sigma,native_base_margin_K=actor.base_margin,native_max_step0_dev_K=actor.max_step0_dev,directional_upper_slack_K=up,directional_lower_slack_K=down,direction=direction,observed_source_reserve_K=profile[1],corrected_bidirectional_or_signed_reserve_K=corrected))
    assert result[0]['direction']==0 and abs(result[0]['observed_source_reserve_K']-.12)<1e-12 and abs(result[0]['corrected_bidirectional_or_signed_reserve_K']-.025)<1e-10
    return dict(candidate_source_sha256=CTX_SHA,notebook_pin=CTX_NB_SHA,source_lines='333–361, specifically 348–352',fixture_cases=result,verdict='rejected context candidate; direction 0 must reserve the smaller of upper and lower slack, not the larger. Direction + reserves up and − reserves down; both-risk zero. No source was changed. This is a reserve bound defect, not measured policy regression on real rooms.')

def stats(z):
    z=np.asarray(z,dtype=float)
    assert len(z)>0 and np.isfinite(z).all()
    return dict(n=len(z), **dict(zip(['median_K','p95_K','p99_K','p995_K','max_K'],map(float,np.quantile(z,[.50,.95,.99,.995,1.])))))

def residual_audit(index,data_root):
    pinned(index,INDEX_SHA)
    rows=[r for r in json.loads(index.read_text()) if r['manifest']=='manifest.json' and r['split'] in ('train','validation')]
    assert len(rows)==len(ALLOWLIST) and set(r['id'] for r in rows)==set(ALLOWLIST)
    # Read only explicitly allowlisted causal data. No count_* labels, native targets,
    # action labels, data from newer V72 campaigns, or sealed cases are opened.
    datasets={};provenance=[]
    for r in rows:
        assert r['sha256']==ALLOWLIST[r['id']] and r['relative_data']==f"episodes/{r['id']}/data.npz"
        path=data_root/r['relative_data'];pinned(path,r['sha256'])
        with np.load(path,allow_pickle=False) as d:
            X=d['X'].astype(float);V=d['X_valid'];F=list(d['feature_names']);G=d['global_X'];GF=list(d['global_feature_names']);GV=d['global_valid'];AH=d['ahu_index'];time=d['decision_time'].astype('datetime64[m]')
            x=lambda n:X[:,:,F.index(n)];v=lambda n:V[:,:,F.index(n)];g=lambda n:G[:,GF.index(n)]
            assert all(GV[:,GF.index(n)].all() for n in ('schedule_now','schedule_soon','thermal_steps','skip_adapt')) and np.all(np.diff(time)==np.timedelta64(5,'m'))
            assert X.shape[:2]==(r['steps'],r['rooms'])
            assert np.all(v('area_cells')[:-1] & v('measured_K')[1:] & v('current_pred_K')[:-1])
            a=x('area_cells')[:-1];err=x('measured_K')[1:]-x('current_pred_K')[:-1];assert (a>0).all()
            es=[]
            for ah in np.unique(AH):
                mask=AH==ah
                es.append(np.abs(np.sum(err[:,mask]*a[:,mask],axis=1)/np.sum(a[:,mask],axis=1)))
            e=np.array(es).T
            sched=g('schedule_now')[:-1];flip=np.r_[False,np.diff(sched)!=0]
            recent=flip|np.r_[False,flip[:-1]]|np.r_[False,False,flip[:-2]]
            risk=(g('thermal_steps')[:-1]<=3)|recent|(g('skip_adapt')[:-1]>0)
            preopening=(g('schedule_now')[:-1]==0)&(g('schedule_soon')[:-1]>0)
            risk2=risk|preopening;stable=np.all(x('stable')[:-1]>0,axis=1)
            z=e.max(axis=1)
            group='old_fit' if r['split']=='train' else 'old_cal'
            datasets.setdefault(group,[]).append(dict(ahu=e.ravel(),simultaneous=z,ordinary=z[~risk],preopening_or_risky=z[risk2],other_all_rooms_stable=z[~risk2&stable],other_not_all_rooms_stable=z[~risk2&~stable]))
            canonical=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
            provenance.append(dict(index_row=r,index_row_canonical_sha256=canonical,actual_data_sha256=sha(path),first_decision_utc_or_naive=str(time[0]),last_decision_utc_or_naive=str(time[-1]),ahu_count=int(len(np.unique(AH)))))
    summary={group:{metric:stats(np.concatenate([d[metric] for d in records])) for metric in records[0]} for group,records in datasets.items()}
    assert summary['old_fit']['ahu']['n']==22438 and summary['old_cal']['ahu']['n']==10356
    assert summary['old_fit']['simultaneous']['n']==3452 and summary['old_cal']['simultaneous']['n']==1726
    return dict(source_index_sha256=INDEX_SHA, archive_rows=provenance, loaded_array_keys=['X','X_valid','feature_names','global_X','global_valid','global_feature_names','ahu_index','decision_time'], explicitly_no_label_array_reads=True, description='Causal area-weighted room forecast t vs gateway measured room t+1: same previous-solve-input physical target under pinned timing. Absolute area-weighted signed room residual separately each AHU; then maximum over all AHUs per complete step. No policy fit or validation claim; six exposed V70 stock trajectories.', stats=summary)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True,help='pinned repository with competition Data')
    p.add_argument('--optimized-source',type=Path,required=True)
    p.add_argument('--context-source',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True,help='V70 old occupancy feature archive root (episodes/)')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    out=dict(normalizer=native_audit(args.optimized_source,args.repo/'Co_Kaggle/g8/competition_material/Data'),context=contextual_defect(args.context_source),return_residual=residual_audit(args.index,args.data_root))
    rendered=json.dumps(out,indent=2,sort_keys=True)+'\n'
    if args.out: args.out.write_text(rendered)
    else: print(rendered,end='')
if __name__=='__main__':main()
