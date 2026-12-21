"""Fixed FeMoCo b6 resource continuation with no use of the sixth precision bit."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs,evaluate_words
from dead_branch_completion import dead_mask,optimize
from minimum_mixed_basis import estimate,emit
from compact_lookup_frontier import dfs_dims

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path);p.add_argument("inherited",type=Path)
p.add_argument("out",type=Path);p.add_argument("--sweeps",type=int,default=8)
p.add_argument("--checks",type=int,default=24)
a=p.parse_args();a.out.mkdir()
with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
with np.load(a.inherited,allow_pickle=False) as dat:inherited=dict(dat)
t=d["actual"];e=d["tree_edges"];w=d["w"];u=d["u"]
n=u.shape[-1]
assert int(d["bits"])==int(inherited["bits"])==5
np.testing.assert_equal(e,inherited["tree_edges"])
np.testing.assert_equal(w,inherited["w"])
np.testing.assert_equal(u,inherited["u"])
base=reconstruct_u_vectors(t/16,e)
dead=dead_mask(t,e,5)
# b6 bit 0 stays zero, and allowed changes on b5 bits 3 and 4 map
# to XOR 48 on b6 bits 4 and 5, with b6 bits 0--3 constant.
cases={"unchanged":t,"inherit_J9":inherited["actual"]}
traces={}
for j in (7,8):
    cases[f"native_J{j}"],traces[f"native_J{j}"]=optimize(t,dead,5,j,a.sweeps,a.checks)
for j in (7,8):
    cases[f"warm_J{j}"],traces[f"warm_J{j}"]=optimize(inherited["actual"],dead,5,j,a.sweeps,a.checks)
m=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2)))
err=evaluate_words(m,t,e,5)["error_2"]
r,b,_=w.shape
rec=dict(scope="Exact fixed chemistry/unchanged factor weights; factor C12 resource scenario only",
         sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
         inherited_sha256=hashlib.sha256(a.inherited.read_bytes()).hexdigest(),
         max_symbolic_inactive=int(dead.sum()),original_E2_Ha=err,rows={})
for name,table in cases.items():
    bt=2*table
    unchanged=(bt^(2*t))==0
    assert np.all(unchanged|dead)
    assert np.all((bt^(2*t))[~unchanged]==48)
    np.testing.assert_array_equal(bt&15,(2*t)&15)
    nu=reconstruct_u_vectors(bt/32,e)
    np.testing.assert_allclose(nu,base,atol=2e-14)
    e2=evaluate_words(m,bt,e,6)["error_2"]
    np.testing.assert_allclose(e2,err,atol=2e-13)
    rows=[]
    for j in (6,7,8,9,10,11):
        for l in (5,6):
            for h in (0,1,2,3):
                q,_=dfs_dims((len(t)-1).bit_length(),j*6,l,h)
                if q>128: continue
                # Full mixed-output search applies later to the selected
                # unbanked layout; the same quotient updates count banked
                # and unbanked layouts without changing words.
                res=estimate(bt,6,l,h,(r,b,12),j,"quotient")
                rows.append(res)
    top=min(rows,key=lambda x:x["proxy_lambda52"])
    forced={f"J{j}":min((x for x in rows if x["J"]==j),key=lambda x:x["proxy_lambda52"]) for j in (6,7,8,9,10,11) if any(x["J"]==j for x in rows)}
    print(name,e2,[(x["J"],x["angle_T_pass"],x["cap_at_lambda52"],x["proxy_lambda52"]) for x in forced.values()],flush=True)
    rec["rows"][name]=dict(max_vector_delta=float(np.max(np.abs(nu-base))),E2_Ha=e2,
                           changed_ordinals=int(np.sum(~unchanged)),trace=traces.get(name,[]),layouts=forced)
    (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    np.savez_compressed(a.out/f"{name}.npz",**{**d,"actual":bt,"bits":6,"words":bt[n:].reshape(d["words"].shape),"templates":2*d["templates"],"mask":15})
    rec["rows"][name]["generated_archive_sha256"]=hashlib.sha256((a.out/f"{name}.npz").read_bytes()).hexdigest()
bestcase,key=min(((name,key) for name,row in rec["rows"].items() for key in row["layouts"]),
                 key=lambda x:rec["rows"][x[0]]["layouts"][x[1]]["proxy_lambda52"])
row=rec["rows"][bestcase]["layouts"][key]
emit(cases[bestcase]*2,6,row,a.out/"best",True)
# Separate lower-width option on its independently completed table.
j7=rec["rows"]["native_J7"]["layouts"]["J7"]
emit(cases["native_J7"]*2,6,j7,a.out/"best-J7",True)
mins={}
for name,j in (("native_J7",7),("native_J8",8)):
    mins[name]=estimate(2*cases[name],6,6,0,(r,b,12),j,"weighted")
    assert mins[name]["angle_T_pass"]==rec["rows"][name]["layouts"][f"J{j}"]["angle_T_pass"]
# Track per-batch layout only for promoted circuits and the exact exhaustive
# companion basis counts. The script regenerates any other per-batch plan.
for name,case in rec["rows"].items():
    for k,opt in case["layouts"].items():
        if (name,k) not in ((bestcase,key),("native_J7","J7")):
            opt.pop("batches")
rec.update(bestcase=bestcase,bestlayout=key,exact_lookup="PASS",
           independent_J7_exact_lookup="PASS",minimum_basis_L6_unbanked=mins,
           emitted_artifacts={key:{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((a.out/key).iterdir())}
                              for key in ("best","best-J7")})
(a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
