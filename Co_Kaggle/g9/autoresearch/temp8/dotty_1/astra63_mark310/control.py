"""Reproduce the n308 calibration from stored S13 only."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from ..ultra_318.strike import verts, V20
from ..ultra_58_phasehub.core import audit_control
from ..astra63_recoverbound298.verifier import K, rat, pt, H, cs
SRC=next(p for p in (Path("submissions/submission_13.csv"),Path("submission_13.csv")) if p.exists())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
PIN="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
assert sha(SRC)==PIN
assert sha(Path("autoresearch/common/official_v20.ipynb"))==V20
with SRC.open() as f:
    rows=[tuple(r[k] for k in ("x","y","angle")) for r in csv.DictReader(f) if r["n"]=="308"]
p=np.array(rows,float)
d=np.where(abs(p[:,2])>1e-8)[0]
assert len(p)==308 and len(d)==112 and np.all(abs(p[np.setdiff1d(np.arange(308),d),2])<1e-6)
v=verts(p).reshape(-1,2)
assert max(v.max(0)-v.min(0))<17.995554047370
p[:,:2]=(p[:,:2]-v.min(0))*1.0000002+1e-6
D=Path(__file__).parent
a=audit_control(D/"control",p,17.9999)
s=D/"control"/a["file"]
with s.open() as h:
    q=[tuple(rat(r[k]) for k in ("x","y","angle")) for r in csv.DictReader(h)]
half=pt("17.9999")/2
wall=min((half-H(b)-abs(t-half)).l for x,y,b in q for t in (x,y))
sep=K; pairs=0; normals=[cs(t[2]) for t in q]
for i,(x,y,a0) in enumerate(q):
    c,s0=normals[i]
    for j,(u,v,b) in enumerate(q[:i]):
        pairs+=1; e,f=normals[j]; rx,ry=x-u,y-v
        need=(1+abs(c*e+s0*f)+abs(c*f-s0*e))/2
        proj=[abs(rx*c+ry*s0),abs(rx*s0-ry*c),abs(rx*e+ry*f),abs(rx*f-ry*e)]
        sep=min(sep,max(z.l for z in proj)-need.h)
assert min(sep,wall)>0 and pairs==47278
print(json.dumps(dict(donor=308,raw_near_upright=196,raw_oblique_labels=d.tolist(),
    score_offer=False,verify=a,
    pins=dict(S13=PIN,v20=V20),witness_sha256=sha(s),
    exact=dict(pairs=pairs,scale=K,pair_gap=sep,wall_gap=wall)),indent=2))
