"""Write the compact receipt from included scoped audit outputs."""
from pathlib import Path
import argparse, json

def read(path):
    if path.exists():return json.loads(path.read_text())
    return None

def draw(out):
    primary=read(out/'primary/receipt.json')
    P=primary['cases']
    A=read(out/'arbitrary2/receipt.json')['cases'][0]
    B=read(out/'n89strict/receipt.json')['cases'][0]
    check=read(out/'audit.json')
    shell=read(out/'wall_robust.json')
    N={'pin':primary['baseline'],'v20':primary['v20'],'score_offer':False,
        'scope':'remaining donor retains all relative centers and orientations; common translation allowed',
        'positive_control':P[0]['positive'],'negative_control':P[0]['geometry']['layers'][2]['survivors']==1,
        'strict':{},'stretch':{},'independent':{k:check[k] for k in ('clique_exhaustive_controls',
                           'independent_minkowski_separation_comparisons','independent_pairs')}}
    def grain(c):
        return dict(n=c['n'],target=c['target'],source=c['source'],
             layers=[{k:w[k] for k in ('k','states','area_closed','gridcover_closed',
                        'disk_clique_closed','survivors','max_area')} for w in c['geometry']['layers']])
    def closed(r):
        z=r['coherent'] or r['distinct_centers']
        return z[0] is None and not z[2]
    def merge_layer(r,angles,refined):
        if not angles:return
        success=[a for a in angles if closed(a)]
        r['angle_closed']=len(success);r['tested_angular']=len(angles)
        r['survivors']-=len(success)
        if refined:
            assert all(x['ids'] in [a['ids'] for a in angles if not closed(a)] for x in refined)
            r['refined_closed']=sum(map(closed,refined));r['tested_refined']=len(refined)
            r['survivors']-=r['refined_closed']
        if r['survivors']==0: assert r['states']==sum(r[k] for k in r if k.endswith('_closed'))
    N['strict']['n90_arbitrary_0_to_2']=grain(A)
    c=grain(P[1]);C=read(out/'finality/angles.json');D=read(out/'refined/receipt.json')
    E=read(out/'k5/angles.json');F=read(out/'k5_refined/receipt.json')
    if C:
        merge_layer(c['layers'][3],C['3'],None);merge_layer(c['layers'][4],C['4'],D)
    if E:merge_layer(c['layers'][5],E['5'],F)
    N['strict']['n90_near_contact']=c
    RR=read(out/'radial3full/receipt.json');RA=read(out/'radial3full/angles.json')
    if RR:
        R=grain(RR['cases'][0])
        if RA:
            F2=read(out/'radial3_refined/receipt.json')
            merge_layer(R['layers'][0],RA['3'],F2)
        N['strict']['n90_radius_connected_3']=R
    N['strict']['n89_near_contact']=grain(B)
    N['stretch']['n89_near_contact']=grain(P[2])
    N['stretch']['n90_wall']=check['n90_mandatory_release'][1:]
    N['stretch']['n90_wall_free_bearings']=[q for q in shell if (q['width'],q['position_guard']) in [(9.98,.006),(9.93152,.03)]]
    (out/'summary.json').write_text(json.dumps(N,indent=2)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);z=a.parse_args();draw(z.out)
if __name__=='__main__':main()
