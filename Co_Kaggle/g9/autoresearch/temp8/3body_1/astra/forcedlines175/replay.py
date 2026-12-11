"""Certificate for frozen n174 diagonal-bar source; the n175 pose group is never opened."""
import csv, io, json, hashlib, sys, math
from decimal import Decimal
import numpy as np
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle
S=1_000_000;H=6_881_950; D=707_100; R=499_990; PHASES=(770_000,990_000); JITTER=1
STEP=100_000; TEST_R=400_000; CELL_R=70_711
iv=mp.iv;iv.dps=65;Q=iv.mpf
def run(src):
    with open(src,'rb') as f:
        header=f.readline(); rec=[]
        for line in f:
            if line.split(b',',2)[1]==b'174':rec.append(line)
            if len(rec)==174:break
    B=header+b''.join(rec);rows=list(csv.DictReader(io.StringIO(B.decode())))
    assert [int(r['square_id']) for r in rows]==list(range(174))
    routes={}
    for route in ['literal','round_trip','default']:
        rr=rows if route=='literal' else pd.read_csv(io.BytesIO(B),float_precision=None if route=='default' else route).astype(str).to_dict('records')
        _,_,side,why=evaluate_single_puzzle(174,rr);assert why=='ok' and Q(side)<Q('13.7639')
        routes[route]={'side':side,'reason':why}
    C=[];corners=[]
    for r in rows:
        a=Q(r['angle']);c=iv.cos(a);s=iv.sin(a);x=Q(r['x']);y=Q(r['y']);e=(abs(c)+abs(s))/2
        assert abs(x)+e<Q(H)/S and abs(y)+e<Q(H)/S # the submitted centers are already in the centered box
        if r['angle']=='0.0': continue
        X,Y=[int(round(Decimal(r[p])*S)) for p in ('x','y')]
        u,v=Q(X)/S-x,Q(Y)/S-y;M=max(abs(c),abs(s))
        # Verify the micro-grid L1 diamond is INSIDE the actual rotated square (all supporting faces).
        assert abs(c*u+s*v)+Q(D)/S*M<Q('.5') and abs(-s*u+c*v)+Q(D)/S*M<Q('.5')
        assert iv.sqrt(u**2+v**2)+Q(R)/S<Q('.5') # smaller fixed disk inside literal square
        C.append((X,Y))
    assert len(C)==16 and len(set(C))==16
    def forced(centers):
        result=[];caps=[]
        for phase in PHASES:
            assert 0<phase-JITTER and phase+JITTER<S and 12*S+phase+JITTER<2*H<13*S+phase-JITTER
            perline=[];segments=[]
            for k in range(13):
                z=-H+phase+k*S; intervals=[]
                for X,Y in centers:
                    # Common chord for ALL lines y=z+epsilon, |epsilon|<=JITTER.
                    r=D-abs(z-Y)-JITTER
                    if r>0:intervals.append((X-r,X+r))
                ix=sorted(intervals);pieces=[];left=-H
                for a,b in ix:
                    assert -H<a<b<H
                    if a>left: pieces.append((left,a))
                    left=max(left,b)
                if H>left:pieces.append((left,H))
                cap=0
                for a,b in pieces:
                    m,f=divmod(b-a,S);cap+=m
                    for i in range(m):
                        # Strictly inside the shared mandatory core of length 1-f; endpoints trimmed by 1 micron.
                        lo,hi=a+i*S+f+1,a+(i+1)*S-1
                        if lo<=hi:segments.append((lo,hi,z))
                perline.append(cap)
            assert sum(perline)==158
            result+=segments;caps.append({'phase_offset_from_lower_wall':phase/S,'per_line_upright_cap':perline,'total_cap':sum(perline),'forced_segments':len(segments)})
        return result,caps
    Hor,Hc=forced(C);Ver,Vc=forced([(y,x) for x,y in C])
    # Exact finite cell cover of whole domain of possible entrant centers (wall bound from its radius-.5 disk).
    L=H-S//2
    edges=list(range(-L,L,STEP))+[L]
    assert len(edges)==len(set(edges)) and all((b-a)%2==0 and b-a<=STEP for a,b in zip(edges,edges[1:]))
    g=np.array([(a+b)//2 for a,b in zip(edges,edges[1:])],dtype=np.int64)
    xx,yy=np.meshgrid(g,g,indexing='ij');xx=xx.ravel();yy=yy.ravel();N=len(xx)
    dline=np.full(N,4*(2*H)**2,dtype=np.int64)
    dsource=dline.copy()
    # All individual products and sums up to 4*(2H)^2 fit int64, verified here.
    assert 4*(2*H)**2<2**62
    for X,Y in C:dsource=np.minimum(dsource,(xx-X)**2+(yy-Y)**2)
    for pairs,axis,other in [(Hor,xx,yy),(Ver,yy,xx)]:
        for a,b,z in pairs:
            dx=np.maximum(np.maximum(a-axis,axis-b),0);dline=np.minimum(dline,dx**2+(other-z)**2)
    # Interior force cores are valid for all generic shifts; generic line can move at most one micron.
    cover_lines=dline<TEST_R**2;cover_source=dsource<(TEST_R+R)**2
    assert np.all(cover_lines|cover_source)
    assert 2*CELL_R**2>=STEP**2 and TEST_R+CELL_R+JITTER<S//2
    # Extra margin report in integer microns for the sample points, verified globally, not needed for proof.
    def covers(r):return bool(np.all((dline<r*r)|(dsource<(r+R)**2)))
    lo=0;hi=TEST_R
    while lo+1<hi:
        mid=(lo+hi)//2
        if covers(mid):hi=mid
        else:lo=mid
    assert covers(hi) and not covers(hi-1)
    return dict(source_group_sha256=hashlib.sha256(B).hexdigest(),source_routes=routes,box_width='13.7639',bar_literal_ids=[int(r['square_id']) for r in rows if r['angle']!='0.0'],n175_poses_read=False,
                arithmetic='coordinates integer microns after certified inscribed obstacles; interval trigonometry 65 digits before rounding',
                source_obstacles={'microdiamond_L1_radius':D,'inscribed_disk_radius':R},horizontal=Hc,vertical=Vc,
                generic_jitter_each_phase_microns=JITTER,forced_core_endpoint_inset_microns=1,center_domain_halfspan_microns=L,samples_per_dimension=len(g),center_cells=N,maximum_cell_diameter_axis_microns=STEP,safe_cell_radius_microns=CELL_R,
                coverage_test_radius_microns=TEST_R,necessary_segments_hit_at_test_radius=int(cover_lines.sum()),source_disks_hit_at_test_radius=int(cover_source.sum()),uncovered_cells=int((~(cover_lines|cover_source)).sum()),smallest_uniform_integer_test_radius_microns=hi,
                max_distance_to_forced_occupancy_or_fixed_core_from_every_possible_center_microns_strictly_less_than=int(hi+CELL_R+JITTER),unit_inscribed_radius_microns=S//2,
                conclusion='With 16 literal fixed bar units and 158 arbitrary-position upright units, no additional full square of any bearing fits at W<=13.7639. A 175th with this unchanged bar requires >=2 new non-upright units and <=157 uprights. No statement about those alternatives.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
