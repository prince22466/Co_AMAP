#!/usr/bin/env python3
"""Compact receipt, with every economic scan point checked against official costs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--g10',type=Path,required=True)
    arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    sys.path.insert(0,str(a.g10/"competition_material/google-verifiable-quantum-circuit-compilation"))
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    here=Path(__file__).resolve().parent
    score14=3355599588.3155375
    target=score14/30
    lam=math.sqrt(559.1324731485038*3.914898)
    bybits={}
    for x in csv.DictReader((here/'frontier.tsv').open(),delimiter=' '):
        r,b,c,t,j,m=(int(x[k]) for k in ('R','B','C','bits','J','min_rank'))
        C=SpinFreeData_V1(r,b,c,76,10,t)
        oc,ic=C.outer_state_prep_qubit_cost(),C.inner_state_prep_qubit_cost()
        T=C.outer_state_prep()+C.inner_state_prep()+C.givens_rotations()
        Q=oc['persistent']+ic['persistent']+max(oc['temporary'],ic['temporary'])+j*t
        assert (T,Q)==(int(x['T']),int(x['Q']))
        if m==320 and float(x['price_per_addr'])==5.283019 and j==5 and t not in bybits:
            bybits[t]=dict(R=r,B=b,C=c,bits=t,J=j,heuristic_toffoli=T,optimistic_qubits=Q,
                           added_angle_toffoli_budget=target/(lam*Q)-T,
                           conditional_cost=float(x['proxy_cost']))
    shape=json.loads((here/'shape.json').read_text())
    dual=json.loads((here/'dual_rank.json').read_text())
    test=next(x for x in dual[0]['tests'] if x['t']==.0036)
    probe=json.loads((here/'proxy_lookup.json').read_text())
    B10=next(x for x in shape['search'] if x['B']==10)['full']
    cliff=[]
    for r,b,c in ((10,40,32),(16,36,20)):
        stock=[]
        for t in range(8,129-(76+r*b-1).bit_length()):
            m=SpinFreeData_V1(r,b,c,76,10,t)
            oc,ic=m.outer_state_prep_qubit_cost(),m.inner_state_prep_qubit_cost()
            T=m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
            Q=oc['persistent']+ic['persistent']+max(oc['temporary'],ic['temporary'])+t
            stock.append((lam*T*Q,t,T,Q))
        floor,bits,T,Q=min(stock)
        cliff.append(dict(R=r,B=b,C=c,bits=bits,heuristic_T=T,Q_J1=Q,score_floor=floor))
    frozen=json.loads((here/'frozen_b10.json').read_text())
    content=dict(scope="FeMoCo necessary bounds and non-fit lookup proxy costs; not an original solution artifact",
                 resource_model_check_count=sum(1 for _ in (here/'frontier.tsv').open())-1,
                 target=target,strict_lambda_floor=lam,
                 identity_contraction=dict(zip(['sum_trace_squared','sum_frobenius_squared'],shape['identity_contraction'])),
                 B_ge_10=shape['max_excluded'],
                 B10_probe=B10,
                 B10_joint_dual_contractions={k:dual[0][k] for k in ['trace_cross','norm_squared']},
                 B10_joint_rank_witness=test,
                 frozen_verified_witness=frozen,
                 shape_free_oracle_floors_at_bits_ge8=cliff,
                 rank320_budget_by_precision_J5=bybits,
                 sampled_lookup_proxy_min=min(probe['rows'],key=lambda x:x['best']['score_at_lambda_floor']),
                 sampled_lookup_proxy_min_b7=min((x for x in probe['rows'] if x['bits']==7),
                                                  key=lambda x:x['best']['score_at_lambda_floor']))
    content["source_hash_sha256"]={name:hashlib.sha256((here/name).read_bytes()).hexdigest() for name in
                                 ['shape_congruence.py','dual_rank.py','frontier.cpp','lookup_frontier.py','b10_probe.json','verify_b10_witness.py']}
    a.out.write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")

if __name__=='__main__':
    main()
