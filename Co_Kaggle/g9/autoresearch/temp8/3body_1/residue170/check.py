"""One exact phase, scale 1,000. No geometry loaded."""
import json
if not __debug__:
    raise RuntimeError("Enable assertions")
assert 2*707**2 < 1000**2 < 2*708**2
assert 7*708 < 5000 and 12*708 < 10000
assert 2*10+2*45+12*5==65+sum(range(17,26,2))==170
p,q=999,869
assert 528<p<1000 and 528<q<1000
rows=[]
for u,v in [(0,0),(180,0),(-180,0),(0,180),(0,-180)]:
    A,B=abs(p-764-u),abs(q-764-v)
    assert max(A,B)<500
    distances=sorted([1000+i*A+j*B for i in [-1,1] for j in [-1,1]])
    assert all(t<=707 or t>=708 for t in distances)
    rows.append([u,v,distances,sum(t<=707 for t in distances)])
assert [r[-1] for r in rows]==[1,0,2,1,1]
print(json.dumps(dict(width_milli=13528,phase_milli=[p,q],charges=rows,
                      upright_cap=169-sum(r[-1] for r in rows)),indent=2))
