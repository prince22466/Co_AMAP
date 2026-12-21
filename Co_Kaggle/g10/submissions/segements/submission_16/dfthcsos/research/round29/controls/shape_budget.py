"""Outer shape pricing scenarios at the observed wide FeMoCo lookup budget."""
import argparse
import hashlib
import json
from pathlib import Path
from dfthcsos.verify import heuristic_costs

CAP=3355599588.3155375/(1.851791184745198+3.)

def card(shape,T,J,ang_Q,lam,bit=7):
    r,b,c=shape
    width=(76+r*b-1).bit_length()
    if width!=12:
        raise ValueError(f"{shape} not matched to observed 12 selection wires")
    h=heuristic_costs(76,r,b,c,bit)
    Q=h["persistent_qubits"]+J*bit+max(ang_Q-width-J*bit,h["temporary_qubits"])
    tot=2*T+h["toffoli"]
    return dict(shape=list(shape),rows=r*b,channels=r*c,heuristic_T=h["toffoli"],
                heuristic_inner_temp=h["inner_state_prep_temporary_qubits"],scored_Q=Q,
                T_total_at_observed_lookup=tot,cost_scenario=tot*Q*lam,lambda_cap_at_observed_lookup=CAP/(tot*Q))

def run(a):
    old=json.loads(a.exact.read_text())
    t=old["exact_resource_api"]
    forward=int(t["angles_toffoli_per_pass"])
    peak=int(t["angles_qubits"]); J=5
    lam=a.lambda_scenario
    base=card((33,69,24),forward,J,peak,lam)
    assert base["scored_Q"]==t["qubits"] and base["T_total_at_observed_lookup"]==t["toffoli"]
    rows=[]
    for r in range(24,43):
        for b in range(54,99):
            for c in range(18,33):
                if not (2200<=r*b<=2350 and r*c>=740):continue
                rows.append(card((r,b,c),forward,J,peak,lam))
    under=[x for x in rows if x["cost_scenario"]<=CAP]
    assert under
    # Pareto frontier promises neither preserved E2 nor fixed lookup count:
    # these are independent numerical dimensions worth comparing in a fit.
    frontier=[x for x in under if not any(
        y["cost_scenario"]<x["cost_scenario"] and
        y["channels"]>=x["channels"] and
        y["rows"]>=x["rows"] and
        y["shape"][1]>=x["shape"][1]
        for y in under)]
    exact_match={}
    for s in ((33,69,24),(36,64,22),(35,64,23),(34,67,24),(32,72,25),(31,74,26),
              (30,76,26),(29,79,27),(28,81,28),(27,85,29),(26,88,31),(25,91,32),(24,95,32)):
        z=card(s,forward,J,peak,lam)
        z["scenario_under_cap"]=z["cost_scenario"]<=CAP
        exact_match["x".join(map(str,s))]=z
    print({k:(round(v["cost_scenario"]/1e6,3),v["scored_Q"]) for k,v in exact_match.items()})
    out=dict(archive_sha256=old["archive_sha256"],
        receipt_sha256=hashlib.sha256(a.exact.read_bytes()).hexdigest(),
        formula_scope="State-prep and Givens are exact per shape. ANGLE T and normalization are held scenarios, not measurements or lower bounds on other shapes; chemistry must be fit and independently checked.",
        J=J,bitmap_bits=7,observed_angle_T_per_pass=forward,observed_angle_peak_Q=peak,lambda_scenario=lam,
        area_shape_count=len(rows),scenario_in_budget_count=len(under),selected_cases=exact_match,
        chosen_frontier=sorted(frontier,key=lambda x:x["cost_scenario"])[:50])
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exact",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--lambda-scenario",type=float,default=56.)
    run(p.parse_args())
