"""Owned historical S3-only exact frame builder; gate deliberately held outside generator."""
from argparse import ArgumentParser
import csv,hashlib,json,math,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact

TARGET=962
BUFFER=1.6e-7
SP=1.00000004

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frames_needed(n,L,N=TARGET):
    q=math.floor(L)
    t=0
    while n+t*(2*q+t)<N:t+=1
    return t

def root_rank(sides):
    with sides.open()as f:
        r=list(csv.DictReader(f));assert [int(a['n'])for a in r]==list(range(1,1001))
    v=[]
    for a in r:
        if not a['s3']:continue
        n=int(a['n']);L=float(a['s3']);t=frames_needed(n,L)
        v.append((L+t,n,t,L))
    return sorted(v)[:6]

def frame_rows(P,t):
    # Old geometry never rescaled by the generator. Each appended true
    # square is guarded against the old side and other literal new squares.
    p=P.copy();lo=np.array(bounds(p)[:2]);p[:,:2]-=lo
    b=bounds(p);L=max(b[2]-b[0],b[3]-b[1]);k=math.floor(L);Q=[]
    for i in range(t):
        Q.extend((L+BUFFER+.5+i*SP,.5+j*SP,0.)for j in range(k+t))
    for j in range(t):
        Q.extend((.5+i*SP,L+BUFFER+.5+j*SP,0.)for i in range(k))
    p=np.asarray([*p,*Q])
    assert len(p)==len(P)+t*(2*k+t)
    return p,L

def make(args):
    F=json.loads(args.manifest.read_text())
    X=args.slices
    if args.git:
        raw=subprocess.check_output(['git','-C',str(args.git),'show',f"{F['ref']}:{F['path']}"])
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==F['blob']
        r=raw.splitlines(keepends=True)
        for t in F['six']:
            (X/f"{t['n']}.csv").write_bytes(b'id,n,square_id,x,y,angle\n'+b''.join(r[t['first']-1:t['last']]).rstrip()+b'\n')
    D=args.out;D.mkdir(parents=True,exist_ok=True)
    table=root_rank(args.sides)
    assert [n for _,n,_,_ in table]==[p['n']for p in F['six']]
    spec=dict(scope='generator saw original S3-only raw donor slices; no S4 data or numerical gate read',fixed_count=TARGET,
              screening='all frozen S3 scalar sides, six top predicted roots; none from S4',tie_break='predicted side, then smaller root count',
              seat_guard=BUFFER,grid_spacing=SP)
    result=[]
    for predicted,n,t,L in table:
        p=X/f'{n}.csv';info=next(z for z in F['six']if z['n']==n);assert sha(p)==info['sha256']
        [(k,raw)]=list(groups(p));assert k==n
        src=routes(n,raw);assert all(t['side']for t in src.values())
        Q,W=frame_rows(np.asarray(raw,float),t)
        if len(Q)<TARGET:raise RuntimeError('invalid capacity')
        clipped=len(Q)-TARGET
        Q=Q[:TARGET];b=bounds(Q)
        u=max(b[2]-b[0],b[3]-b[1])
        q=exact(Q,u,D,f's3_seed{n}_ring{t}')
        assert q['side']is not None
        result.append(dict(root_n=n,rings=t,predicted_width=predicted,original_donor_exact_routes=src,
                old_root_sha=sha(p),capacity=len(Q)+clipped,deleted_after_frame=clipped,exact_witness=q))
    j=min(result,key=lambda r:r['exact_witness']['side'])
    final=dict(spec=spec,builds=result,matched_no_build=next(x for x in result if x['root_n']==962),
               selected_root=j['root_n'],best=j['exact_witness'])
    (D/'receipt.json').write_text(json.dumps(final,indent=2)+'\n')
    print(j['root_n'],j['exact_witness']['side'],j['exact_witness']['csv'])
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("sides",type=Path);a.add_argument("manifest",type=Path);a.add_argument("out",type=Path)
    p=a.add_mutually_exclusive_group(required=True);p.add_argument("--slices",type=Path);p.add_argument("--git",type=Path)
    z=a.parse_args()
    if z.git is None:make(z)
    else:
        with TemporaryDirectory(prefix="s3-frozen-")as t:z.slices=Path(t);make(z)
if __name__=="__main__":main()
