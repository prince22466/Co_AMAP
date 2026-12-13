"""Recheck archived strict wall latch witnesses and guarded aperture cuts."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ..ultra_318.strike import verts,intra
from ..ultra_190_y.aperture import Aperture,whole_core_cap
from ..ultra_190_y.family_audit import audit_clique,lower
from .latch import body,connector,standard,credit,WALLS,audit_pair

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    base=json.loads(args.source.read_text())
    res=[]
    ov=Aperture()
    try:
        for B in base:
            L=B['L'];X=standard(L)
            eq=0.;closest=1.;tested=[]
            for row in B['refined']:
                P,_=body(L,row['torso']);Q=connector(row['shaped'],row['bearing'])
                t=np.asarray(row['translation']);Q[:,:2]+=t
                e=float(np.max(abs(np.array([row['normal'],WALLS[row['wall']]])@t-row['contact_rhs'])))
                eq=max(eq,e);d=audit_pair(P,Q)
                assert np.min(d)>=2e-8 and np.min(d[row['contact_tile']])<=1.3e-5
                closest=min(closest,float(np.min(d)))
                z=np.r_[P,Q]
                assert verts(z).min()>=0 and verts(z).max()<=L and intra(z)>=2e-8
                for tier in row['tiers']:
                    s,tau=tier['shift'],tier['rotation']
                    m,v,n,free,_=ov.overlay(z,L,s,tau,X,X,get_sites=False)
                    assert n==tier['axes_center_components'] and abs(free-tier['free_area'])<1e-10
                    assert np.max(abs(v-np.asarray(tier['marker_options'])),initial=0.)<5e-10
                    f,_=whole_core_cap(z,X,X,L,m,s,tau)
                    assert f+len(z)==tier['aperture_flow']
                    audit_clique(v,tier['cliques'])
                    assert len(tier['cliques'])+len(z)==tier['clique_cap']
                    assert tier['total_cap']==min(len(z)+f,len(z)+len(tier['cliques']),credit(z,tau,L)[1])
                    tested.append(tier['total_cap'])
            inventory=[r['total_cap'] for r in B['all_records']]
            assert len(inventory)==B['unique_inventory_pass']
            assert max(inventory)==B['initial_max']
            actual=B['best_legal']
            rec=dict(L=L,torso_models=B['torso_models'],exact_latch_configurations=B['latch_geometries'],
                     distinct_inventory_pass=B['unique_inventory_pass'],nominal_family_max=max(inventory),
                     aperture_rechecks=len(tested),aperture_cap=max(tested),max_support_equation_residual=eq,
                     min_between_piece_clearance=closest,legal_count=actual['n'],legal_side=actual['side'],
                     legal_four_routes=lower(args.source.parent/actual['file'],L),
                     primary_receipt_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
            print(rec,flush=True);res.append(rec)
        args.out.write_text(json.dumps(res,indent=2)+'\n')
    finally:ov.close()
if __name__=='__main__':main()
