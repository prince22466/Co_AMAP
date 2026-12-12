"""Audit public numeric bounds against S13, without loading external poses."""
import argparse
from fractions import Fraction
from hashlib import sha256
from html.parser import HTMLParser
import json
from math import floor, fsum, isqrt, sqrt
from pathlib import Path
from closure import load,side

BASE_PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
EPS=1e-8

class Frontier(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows={}
        self.n=None
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='tr' and 'data-n' in attrs:
            self.n=int(attrs['data-n'])
            self.rows[self.n]=[]
        elif tag=='td' and self.n is not None:
            self.rows[self.n].append(attrs.get('data-value'))
    def handle_endtag(self,tag):
        if tag=='tr':
            self.n=None

def projected(old,leads):
    best=old.copy()
    for n,L in leads:
        for s in range(1,isqrt(1000//n)+1):
            m,S=n*s*s,L*s
            k=floor(S)
            for t in range(34):
                cap=min(1000,m+t*(2*k+t))
                for i in range(1,cap+1):
                    best[i]=min(best[i],S+t)
                if cap==1000:
                    break
    d={i:(old[i]-best[i])/sqrt(i) for i in sorted(old) if old[i]-best[i]>EPS}
    return dict(count=len(d),gain=fsum(d.values()),top=sorted(d.items(),key=lambda x:-x[1])[:10])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('frontier',type=Path)
    parser.add_argument('couzo',type=Path)
    parser.add_argument('polkovskyi',type=Path)
    parser.add_argument('out',type=Path)
    p=parser.parse_args()
    digest=lambda path:sha256(path.read_bytes()).hexdigest()
    assert digest(p.baseline)==BASE_PIN
    data=load(p.baseline)
    old={n:min(1+isqrt(n-1),side(data[n]) if n in data else 1000.) for n in range(1,1001)}
    base=fsum(old[n]/sqrt(n)-1. for n in old)
    assert abs(base-22.077132078057012)<1e-10
    f=Frontier()
    f.feed(p.frontier.read_text())
    assert set(f.rows)==set(range(1,325)) and all(len(r)==10 for r in f.rows.values())
    series=[('Squares Project/verified',p.frontier,{n:float(row[5]) for n,row in f.rows.items()})]
    for name,file in (('Couzo',p.couzo),('Polkovskyi',p.polkovskyi)):
        d=json.loads(file.read_bytes())['entries']
        assert all(str(n) in d for n in old)
        for tag in ('verified','reported'):
            s={n:float(Fraction(d[str(n)][tag]['bound'])) for n in old if d[str(n)].get(tag)}
            series.append((name+'/'+tag,file,s))
    result=[]
    leads={}
    for name,path,values in series:
        r=[dict(n=n,source_side=v,s13_side=old[n],gain=(old[n]-v)/sqrt(n))
           for n,v in values.items() if old[n]-v>EPS]
        result.append(dict(name=name,sha256=digest(path),compared=len(values),lead=r))
        for row in r:
            n,L=row['n'],row['source_side']
            leads[n]=min(leads.get(n,1000.),L)
    # Positive L-frame arithmetic: n=5 at 2.8 gains five tiles
    # from one equally thick frame (2*floor(2.8)+1=5).
    fake={n:1+isqrt(n-1) for n in old}
    test=projected(fake,[(5,2.8)])
    assert test['count']>0 and test['gain']>0
    assert (10,(4.0-3.8)/sqrt(10)) in test['top']
    p.out.write_text(json.dumps(dict(baseline=base,goal=22.04,tolerance=EPS,
                                      sources=result,unverified_lift=projected(old,leads.items())),indent=2)+'\n')

if __name__=='__main__':
    main()
