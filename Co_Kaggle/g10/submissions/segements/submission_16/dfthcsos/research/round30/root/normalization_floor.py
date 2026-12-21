"""Numerical lower bound for normalization under same-word channel rotations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

def parts(a):
    observed=float(np.square(np.abs(a).sum(axis=0)).sum()/4)
    floor=float(np.abs(a@a.T).sum()/4)
    assert floor<=observed+1.e-10
    return observed,floor

def test():
    f=np.array([[1.,2.],[1.,-2.]])
    assert parts(f)==(5.,4.)
    q=np.array([[0.,-1.],[1.,0.]])
    assert parts(f@q)==parts(f)
    t=.21;q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    assert np.isclose(parts(f@q)[1],parts(f)[1],rtol=0.,atol=1.e-14)
    assert parts(np.eye(3))==(.75,.75)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('receipt',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    test()
    card=json.loads(a.receipt.read_text())
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    assert card['final_archive_sha256']==sha(a.archive)
    h=np.load(a.archive,allow_pickle=False);W=h['W']
    F=np.concatenate((W,h['H2_I'][:,None,:]),axis=1)
    group=[parts(f) for f in F]
    observed,floor=np.asarray(group).sum(axis=0)
    m=card['exact_Word_metrics']['refined']
    assert np.isclose(observed,card['refined_H2'],rtol=0.,atol=1.e-10)
    held1=m['Lambda']-observed
    mind=float(held1+floor)
    gap=m['E_gap']
    tq=card['billed_TQ']
    opt=float(np.sqrt(gap*(2*mind-gap)))
    rec=dict(scope='Bound for unchanged augmented group Grams, gap, one-body and ANGLE table only; not a new verification or global bound.',
             input_sha256=sha(a.archive),rotation_receipt_sha256=sha(a.receipt),known_answer='PASS',
             exact_E1=m['error_1'],exact_E2=m['error_2'],current_Lambda=m['Lambda'],
             H2_observed=float(observed),H2_Gram_floor=float(floor),held_onebody_Lambda=float(held1),
             raw_Lambda_floor=mind,E_gap=gap,normalization_floor=opt,circuit_TQ=tq,
             rotation_only_cost_floor=opt*tq,current_cost=m['lambda_eff']*tq,
             maximum_cost_decrease_fraction=1-opt/m['lambda_eff'],
             per_group_observed_and_floor=group)
    a.out.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in rec.items() if not k.startswith('per_group')},flush=True)
if __name__=='__main__':main()
