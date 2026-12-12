import csv, io, json, hashlib, sys, itertools
from decimal import Decimal
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle

def digest(b):return hashlib.sha256(b).hexdigest()

def select(race_path,source_path):
    rr=next(x for x in json.loads(race_path.read_text()) if x['n']==11)
    assert all(a['k']<b['k'] for a,b in zip(rr['rows'],rr['rows'][1:]))
    record=next((i,r) for i,r in enumerate(rr['rows']) if 'newbest' in r and
                all(x['reason']=='ok' and Decimal(x['side'])<4 for x in r['newbest']['v20'].values()))
    i,r=record;B=source_path.read_bytes()
    assert r['newbest']['sha']==digest(B)
    return B,{'row_zero_based':i,'k':r['k'],'width_recorded':r['side'],'csv_sha256':digest(B),
              'race_manifest_sha256':digest(race_path.read_bytes())}

def verify(b):
    ans={}
    for mode in ('literal','round_trip','default'):
        if mode=='literal':rr=list(csv.DictReader(io.StringIO(b.decode())))
        else:rr=pd.read_csv(io.BytesIO(b),float_precision=None if mode=='default' else mode).astype(str).to_dict('records')
        _,_,side,why=evaluate_single_puzzle(11,rr)
        assert why=='ok' and Decimal(side)<4
        ans[mode]={'side':side,'reason':why}
    return ans

def features(B,dps):
    with mp.workdps(dps):
        F=mp.mpf
        dot=lambda a,b:a[0]*b[0]+a[1]*b[1]
        change=lambda a,b:(a[0]-b[0],a[1]-b[1])
        cross=lambda a,b:a[0]*b[1]-a[1]*b[0]
        rows=list(csv.DictReader(io.StringIO(B.decode())))
        assert [int(r['square_id']) for r in rows]==list(range(11))
        V=[]
        for r in rows:
            x,y,a=[F(r[k]) for k in ('x','y','angle')];c=mp.cos(a);s=mp.sin(a)
            V.append([(x+(i*c-j*s)/2,y+(i*s+j*c)/2) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        n=len(V);axes=[]; ss={};EX=set()
        for d in (0,1):
            mins=[min(v[d] for v in vv) for vv in V]; maxs=[max(v[d] for v in vv) for vv in V];axes.append(max(maxs)-min(mins))
            for sign,xs in [(-1,mins),(1,maxs)]:
                x=sorted([(sign*z,i) for i,z in enumerate(xs)],reverse=True)
                ss[(d,sign)]=(x[0][1],x[0][0]-x[1][0])
        for (d,sign),(i,margin) in ss.items():
            if abs(axes[d]-max(axes))<=F('1e-8') and margin>=F('.0001'): EX.add(i)
        edges={};sep=F('.01');tol=F('.0001')
        for i,j in itertools.permutations(range(n),2):
            for f in range(4):
                p=V[i][f];t=change(V[i][(f+1)%4],p);N=(t[1],-t[0])
                gaps=[dot(change(q,p),N) for q in V[j]]
                for cj,g in enumerate(gaps):
                    tab=dot(change(V[j][cj],p),t)
                    if abs(g)<=tol and min(gaps[:cj]+gaps[cj+1:])>=sep and sep<tab<1-sep:
                        edges.setdefault((i,j),[]).append((f,cj))
        counts=dict(directed_face_corner_relations=sum(map(len,edges.values())),unordered_contact_pairs=len({tuple(sorted(x)) for x in edges}),directed_triangles=0,local_start_triangles=0,noncollinear_triangles=0,unique_extreme_triangles=0)
        potential=0;directed_graph_only=0
        for i,j,k in itertools.permutations(range(n),3):
            if i>=j or i>=k:continue  # cyclic canonicalization; retain both chiralities
            ijk=(i,j,k);ks=tuple(zip(ijk,ijk[1:]+ijk[:1]))
            if not all(a in edges for a in ks):continue
            directed_graph_only+=1
            for arc in itertools.product(*(edges[a] for a in ks)):
                counts['directed_triangles']+=1
                ff=[v[0] for v in arc];cc=[arc[q-1][1] for q in range(3)]
                if not all(c in (f,(f+1)%4) for c,f in zip(cc,ff)):continue
                counts['local_start_triangles']+=1
                ts=[change(V[m][(f+1)%4 if c==f else f],V[m][c]) for m,c,f in zip(ijk,cc,ff)]
                zz=[cross(ts[q],ts[(q+1)%3]) for q in range(3)]
                if not (min(zz)>=F('.05') or max(zz)<=F('-.05')):continue
                counts['noncollinear_triangles']+=1
                if any(m in EX for m in ijk):counts['unique_extreme_triangles']+=1
        # Diagnostic count uses exactly the accepted relations, ignoring directions.
        ee={tuple(sorted(k)) for k in edges}
        counts['undirected_triangles']=sum(all(tuple(sorted(v)) in ee for v in itertools.combinations(q,2)) for q in itertools.combinations(range(n),3))
        counts['directed_simple_cycles_3']=directed_graph_only
        def disp(x):
            return '<1e-25' if abs(x)<F('1e-25') else mp.nstr(x,13)
        extreme_summary={('x','y')[d]:{'span':disp(axes[d]),'width_defining':abs(axes[d]-max(axes))<=F('1e-8'),
                      'lower_owner_margin':disp(ss[d,-1][1]),'upper_owner_margin':disp(ss[d,1][1])}
                      for d in (0,1)}
        return {'counts':counts,'unique_extreme_square_count':len(EX),'axis_extremes_no_square_ids':extreme_summary}
def main():
    race,source=map(Path,sys.argv[1:3])
    B,pr=select(race,source);vd=verify(B);a=features(B,60);b=features(B,85);assert a==b
    return {'source':pr,'pinned_v20':vd,'feature_gate':a,'two_precisions_agree':[60,85],
            'eligibility':'present' if a['counts']['unique_extreme_triangles'] else 'absent',
            'oracle_calls_before_receipt':0,'unmasked_port_values_returned':0}
if __name__=='__main__':print(json.dumps(main(),indent=2))
