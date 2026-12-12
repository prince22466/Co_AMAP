"""Run from temp8; optional single argument is the output directory."""
import os,subprocess,tempfile
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from setup import *
sys.path.insert(0,str(Path.cwd()))
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert


pins={'held':'3d99d0d79cb1b7b3e38c572079578bf828d3302c88a49b043c2d946145be637a','lapped':'67f88450cda742a46ab8b2087aad811c9acd06c376e329daf0f1724e9e103914'}
def lower(mode,held):
    f=Path(__file__).resolve().parent.parent/"astra63_terminal69"/mode/'assembly_68_8.82219.csv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pins[mode]
    with f.open()as fh:rows=list(csv.DictReader(fh))
    assert len(rows)==68 and all(int(t['square_id'])==i and t['n']=='68'for i,t in enumerate(rows))
    raw=[tuple(t[k] for k in ('x','y','angle'))for t in rows]
    poses=[tuple(rat(t)for t in row)for row in raw]
    labels=[*P.keys(),*range(86,94)]
    assert len(set(labels))==68
    free=[]
    for i,pose in zip(labels,poses):
        if i in held:
            assert all(sm(abs(x-y),'.0005')for x,y in zip(pose,P[i]))
        else:
            free.append(i)
        x,y,a=pose
        h=H(a)
        assert all(big(q,h)and sm(q+h,'8.822194655729746')for q in (x,y))
    assert free==[48,80,81,82,*range(86,94)]
    def dot(n,d):return n[0]*d[0]+n[1]*d[1]
    min_sat=K
    for i,(x,y,a) in enumerate(poses):
        for X,Y,b in poses[:i]:
            d=(x-X,y-Y)
            gap=rad(a,b)+pt('.5')
            axes=[]
            for t in (a,b):
                c,s=cs(t);axes.extend(((c,s),(-s,c)))
            best=max((abs(dot(n,d))-gap).l for n in axes)
            min_sat=min(min_sat,best)
    assert min_sat>0
    lo=[j for j in free if sm(poses[labels.index(j)][1],'3.35')]
    assert len(lo)==7
    cert=audit(raw)
    assert all(v['side'] and float(v['side'])<8.822194655729746 for v in cert.values())
    return dict(raw_sha=pins[mode],pairs=2278,min_sat_1e24=min_sat,lower_labels=lo,
                upper_labels=[j for j in free if j not in lo],routes=cert)

def main():
    root=Path(__file__).resolve().parent
    data,report=setup([48,80,81,82])
    report.update(dict(source_sha=pin,guard_xy='.0005',guard_rad='.0005',width_ceil='8.82720',
                       cut='3.35',core_input_sha=hashlib.sha256(data.encode()).hexdigest(),
                       baseline={k:lower(k,report['retained']) for k in pins}))
    with tempfile.TemporaryDirectory(dir=root)as folder:
        exe=Path(folder)/'term'
        subprocess.run(['g++','-std=c++17','-O3',str(root/'term.cpp'),'-o',str(exe)],check=True)
        s=subprocess.run([str(exe),'8','60'],input=data,capture_output=True,text=True)
        print(s.stdout.strip())
        if s.returncode or not s.stdout.startswith('CLOSED '):
            raise RuntimeError('No verified terminal exclusion: '+s.stdout+s.stderr)
    report.update(dict(lower_search=s.stdout.strip(),upper_cap=5,lower_cap=7,
                       released_donor=[48,80,81,82],released_wall=list(range(86,94)),
                       count_lower=68,count_upper=len(report['retained'])+7+5))
    assert report['count_upper']==68
    blob=json.dumps(report,indent=2,sort_keys=True)+'\n'
    print('Guarded maximum: 56 + 7 + 5 = 68; both assembly controls legal through four readers.')
    print('sha256:',hashlib.sha256(blob.encode()).hexdigest())
    if len(sys.argv)>1:
        target=Path(sys.argv[1]);target.mkdir(parents=True,exist_ok=True)
        (target/'proof.json').write_text(blob)
if __name__=='__main__':main()

