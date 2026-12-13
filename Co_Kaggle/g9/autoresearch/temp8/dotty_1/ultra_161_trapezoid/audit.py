"""Recheck pinned v20 fixtures and area/ideal counts across stored cuts."""
import argparse,hashlib,json
from pathlib import Path
from ..ultra_58_crossweave.receipt import audit
from ..ultra_318.strike import V20

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args();R=args.root
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    A=[]
    for kind in ('compact','paired'):
        P=R/kind; f=P/'report.json';d=json.loads(f.read_bytes())
        c=d['control']['control'];b=audit(P/c['file'],4.15)
        assert b['n']==12 and d['control']['modes']['mixed']['largest_physical']==6
        out=[]
        for q in d['batches']:
            p=q.get('donor',q.get('n'));L=q['width'];rows=q.get('windows',q.get('profiles'))
            sizes=[len(r.get('removed',r.get('ids'))) for r in rows]
            volume=min(r.get('local_free_area',r.get('measured_free'))-k for r,k in zip(rows,sizes))
            assert volume>1.
            caps={m:max(p-k+r['modes'][m]['ideal_cap'] for r,k in zip(rows,sizes)) for m in ('parallel','mixed')}
            assert max(caps.values())<=157
            v=audit(P/q['best']['path'],L);assert v['n']==q['best']['n'] and v['n']<158
            w=dict(donor=p,width=L,cuts=len(rows),least_spare_area=volume,ideal_caps=caps,best=v)
            if 'original' in q:
                oo=q['original'];w['preserved_material']=audit(P/f'{p}_material_control'/oo['file'],L)
            out.append(w)
        A.append(dict(kind=kind,report_sha=hashlib.sha256(f.read_bytes()).hexdigest(),control=b,records=out))
    (R/'audit.json').write_text(json.dumps(A,indent=2)+'\n')

if __name__=='__main__':main()
