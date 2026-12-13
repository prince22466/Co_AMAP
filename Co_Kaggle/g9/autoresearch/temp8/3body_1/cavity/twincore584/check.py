"""Exact constants in the two-solid-core argument. No geometry or pose access.
Optionally pass the G9 scratch root to verify the two prior scalar records.
"""
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

PIN = {
    'gaps.csv': '728ec909e4bae01e0cf3c87982761213231df6bfcfcc825db0701316ea3a4ff5',
    'research_astra_solver/sitepairs149/receipt.json':
        'd351e46d0baf4851d69b1bda1e4d39f540faf4b58ba7ba9f9bccbcf61fa33070',
}
LEGACY584 = '24.67663629802064901923132169163185740947598108993074'
SOURCE148 = '12.65685424949239100000000000000000000000000000000000'


def need(test):
    if not test: raise ArithmeticError('input or inequality failure')


if len(sys.argv)>1:
    src={}
    for name,digest in PIN.items():
        raw=(Path(sys.argv[1])/name).read_bytes()
        need(hashlib.sha256(raw).hexdigest()==digest)
        src[name]=raw.decode()
    rows=csv.DictReader(io.StringIO(src['gaps.csv']))
    need(next(z['submission_9_side'] for z in rows if z['n']=='584')==LEGACY584)
    prior=json.loads(src['research_astra_solver/sitepairs149/receipt.json'])
    need(all(r['side']==SOURCE148 and r['reason']=='ok'
             for r in prior['source_n148_routes'].values()))

W=F('24.68')
R=F('5.6')  # rational inner radius of a solid 8x8 diamond
need(R**2 < 32 and (F(LEGACY584)-19)**2 > 32 and F(LEGACY584)<W)
k=floor(W)
delta=W-k
phase_width=1-delta
need(k==24 and phase_width==F('.32'))
need(11<2*R<12)
# 11 consecutive integers have six of the opposite parity to their center.
floor_charge=2*5*6
need(floor_charge==60 and 6*6+5*5>60 and 6*11>60)
outside=k*k-2*floor_charge
need(outside==456 and 2*64+outside==584)

band=6-R
err=band-phase_width
need(0<band<F(1,2) and err==F('.08'))
lo=ceil(R-delta/2-err)
hi=floor(W-R-delta/2+err)
minimum=ceil(2*R-2*err)
need((lo,hi,hi-lo,minimum)==(6,18,12,12))

near=F('.001')
slack=err+2*near
need(2*near<phase_width and 5+slack<R<6-slack)
need(F('5.5')+F('.5')+slack < R+F('.5'))
need(slack<F('.5'))
force=R+1-6-slack-F('.5')
need(force==F('.018') and force>0)
# Shared row: check the closed form for each possible vertical index gap,
# not a placement search. At e=0, both rows use the +1/2 center offset.
for e in range(12):
    a=max(0,e-6)
    b=e-1-a if e else 0
    need(0<=a<=5 and 0<=b<=5)
    need(abs(F(1,2)+a-e)==b+F(1,2))
    need(minimum-e-11+a+b>=0)
    need(lo-6>=0 and hi+5<k)
# Corner: q=6 and 18; the anchors are six marker steps in Manhattan
# distance and propagate over runs of six exterior cells.
need(lo+5==11 and hi-6==12 and (hi-6)-(lo+5)==1)
# All four endpoint runs: one coordinate fixed at +/-5.5 from
# the near core and +/-6.5 from the far one, the other variable.
for j in range(6):
    near_dist=F('5.5')+j+F('.5')
    far_dist=F('6.5')+12-j-F('.5')
    need(near_dist==6+j and far_dist>=13)
    need(lo+j+F('.5')-lo>0 and hi-1-j+F('.5')-hi<0)
need(0<1-2*force<1)

result=dict(prior_sha256=PIN, legacy_s9_n584=LEGACY584, owned_n148_scalar=SOURCE148,
            side_cap=str(W), inner_radius=str(R), per_diamond_marker_floor=floor_charge,
            center_L1_lock=str(err), index_range=[lo,hi], min_index_L1_gap=minimum,
            strict_forced_displacement=str(force),
            diagonal_center_gap_strict_upper=str(1-2*force),
            exterior_upright_upper=outside-1, two_solid_64_tile_total_upper=2*64+outside-1)
print(json.dumps(result,indent=2))
