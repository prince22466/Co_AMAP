"""Prospective 234 role screen. The previous treatments are inputs only."""
from pathlib import Path
from ..astra63_relock234.bypass import (A,L,W,N,K,FLIP,OPTS,sha,csv,json,hashlib,np,
    p,q,ax,owner,named,normed,contact,sat_pairs,verts,dump,support,wall,rounded,
    SCALE,MARGIN,process_time,tick,sys,nrm,lens,height,coo_matrix,linprog)

BASE=Path(__file__).resolve().parent.parent/'astra63_relock234'
PINS={
'first.py':'ad6f68532400f0b82e8ff43e40dea7dc06ad8a1ddb48e025856677fefe31933c',
'bypass.py':'2f0fc1654a629f4be3f28b81c3ae661d2122b9b515361ce6942e8f211cae3f98',
'first.json':'e2d0078831dc6dda5a634303dfdccdeb12aefb8d572672a812a9c7a9628e080f',
'selection.json':'fe8c52cc8f946a63bdf7ab1a080012b87d70bcf79cb56576f2fa38d6b6f44116',
'bypass.json':'7e23a04348cf9125ba30ff5fae98f85b3f76b335bedc4ff092633b5941106985',
'register.json':'56f36a016efdb02e1fe60471480f03af1a0d6ab48f590df9eda285555af46b35'}
FIRST=contact(35,148)
CHOICE=1
FIX=K+4*N
PRIMARY=65
DIAGNOSTIC=85
TARGET_PAIRS=[[30,138],[204,218],[61,103]]
FROZEN=[[723,0],[3818,2],[1458,0]]

REPO_FIRST="6e7c779a4cece94d009d0777794c70bb2085cf17ecc41f45e9145c358fd58407"

def freeze():
    assert all(sha(BASE/k) in ((v, REPO_FIRST) if k=="first.py" else (v,)) for k,v in PINS.items())
    def read(name):return json.loads((BASE/name).read_text())
    seed=read('first.json');before=read('bypass.json');select=read('selection.json')
    assert read('register.json')['first']==[[FIRST,CHOICE]]
    path=BASE/'first'/seed['verification']['file']
    assert sha(path)==seed['poses_sha256'] and len(seed['verification']['routes'])==4
    X=np.array([[float(z[k])for k in ('x','y','angle')] for z in csv.DictReader(open(path))])
    assert hashlib.sha256(X.tobytes()).hexdigest()==select['seed']==seed['seed_bytes']
    assert np.array_equal(X[:,2],A[:,2])and abs(X[:,:2]-A[:,:2]).max()<.65
    a,b=np.triu_indices(len(X),1)
    assert len(X)==234 and sat_pairs(X,X,a,b).min()>1e-7
    assert verts(X).min()>0 and verts(X).max()<seed['verification']['box']
    assert FLIP==.010 and normed(FIRST,CHOICE,X)[owner[FIRST]]<-.0099999
    assert normed(FIRST,CHOICE,X)[CHOICE]>1e-7
    assert len(before['results'])==len(select['menu'])==76
    residual=[c['edge']for c in before['results']if c['strict']<=15804555000]
    assert residual==TARGET_PAIRS
    menu=[c for c in select['menu']if c['pair']in residual]
    assert [[c['k'],c['next_axis']]for c in menu]==FROZEN
    for e in menu:
        k=e['k'];j=e['next_axis']
        assert named(k)==e['pair'] and abs(normed(k,j,X)[j]+e['cost'])<1e-10
    return dict(pins=PINS,form='zero guard on physical faces, first old face at most -.010',
        first=[FIRST,CHOICE],first_sha=select['seed'],prior_closed=73,
        windows={'primary':PRIMARY/100,'diagnostic_only':DIAGNOSTIC/100},
        S13=L,material=W,menu=menu,rows=K)
if __name__=='__main__':
    out=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    out.mkdir(parents=True,exist_ok=True)
    print('frozen',dump(out/'freeze.json',freeze()))

