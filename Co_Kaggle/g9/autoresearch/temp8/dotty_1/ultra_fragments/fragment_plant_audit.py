"""Recheck the fragment fixture rationally without the optimizer."""
from decimal import Decimal as D
from pathlib import Path
import argparse,itertools,json

def exact(value):
    x=D(str(value));n=x.quantize(D('0.000001'))
    assert abs(x-n)<D('1e-12'),x
    return n

def point(p):
    return tuple(map(exact,p))

def bbox(center,h):
    return tuple(c-h for c in center),tuple(c+h for c in center)

def gap(x,y):
    lo,hi=x;lc,hc=y
    return max(max(c-b,a-d)for a,b,c,d in zip(lo,hi,lc,hc))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('receipt',type=Path);z=a.parse_args()
    p=json.loads(z.receipt.read_text())['plant']
    h=D('.25');half=2*h;L=exact(p['container'])
    f=point(p['source']);trg=point(p['destination'])
    offs=[(-h,-h),(h,-h),(h,h),(-h,h)]
    move=lambda b,d:tuple(a+c for a,c in zip(b,d))
    pos=[move(f,d)for d in offs]; end=[move(trg,d)for d in offs]
    walls=[point(w[:2]) for w in p['wall_square_poses']]
    assert len({w[0]for w in walls})==1 and f[0]<walls[0][0]<trg[0]
    ys=sorted(w[1] for w in walls)
    assert all(0<=y-half<y+half<=L for y in ys)
    maxslit=max([ys[0]-half,L-ys[-1]-half,*[b-a-1 for a,b in zip(ys,ys[1:])]])
    assert D('.5')<maxslit<1 and maxslit==exact(p['maximum_free_vertical_slice'])
    separations=[]
    for r in p['sweeps']:
        i=r['piece']; source=point(r['from_xy']); dest=point(r['to_xy'])
        assert source==pos[i] and sum(a!=b for a,b in zip(source,dest))==1
        lo=tuple(min(a,b)-h for a,b in zip(source,dest))
        hi=tuple(max(a,b)+h for a,b in zip(source,dest))
        assert lo==point(r['swept_low']) and hi==point(r['swept_high']) and min(lo)>=0 and max(hi)<=L
        other=[bbox(w,half)for w in walls]+[bbox(w,h)for j,w in enumerate(pos)if j!=i]
        sep=min(gap((lo,hi),b)for b in other)
        assert sep>=0
        separations.append(sep); pos[i]=dest
    assert len(separations)==12 and pos==end
    assert all(gap(bbox(a,h),bbox(b,h))>=0 for a,b in itertools.combinations(pos,2))
    print(json.dumps(dict(sweeps=len(separations),max_slit=str(maxslit),
                          min_separation=str(min(separations)),material_area='1',
                          all_bearing_intact_exclusion='Unit-diameter disk would cross wall center line.'),
                     sort_keys=True))
if __name__=='__main__':main()
