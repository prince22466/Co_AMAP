"""Static side-only replay. No pose CSV, no geometry optimizer or evaluator."""
from collections import Counter
from decimal import Decimal as D, getcontext
from hashlib import sha256
from pathlib import Path
from math import isqrt
import gzip
import json
import sys

getcontext().prec = 95
S13 = '241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
LEDGER = '6d791aeeaebe7a3724fd489b6cabb5cb08666023887ed341112197597995626d'
Q = 10**18
ROOT = [isqrt(n*Q*Q) for n in range(1001)]


def ceil_ratio(x, n):
    """Integer upper bound for 10^25 times x/sqrt(n), x nonnegative."""
    a,b = x.as_integer_ratio()
    assert a >= 0
    return -((-a*Q*10**25)//(b*ROOT[n]))


def pretty(q):
    return str(D(q)/10**25)


def read(path):
    raw = Path(path).read_bytes()
    assert sha256(raw).hexdigest()==S13
    base = {int(n):D(v) for n,v in (line.split(',') for line in raw.decode().splitlines()[1:])}
    assert sorted(base)==list(range(1,1001))
    return base


def group_id(value):
    side, score = map(D,value)
    if not (side.is_finite() and score.is_finite() and side>0 and score>=0):
        return None
    t = (side/(1+score))**2
    n = round(t)
    return n if 1<=n<=1000 and abs(n-t)<=D('1e-8') else None


def records(base):
    raw = Path('ledger.json.gz').read_bytes()
    assert sha256(raw).hexdigest()==LEDGER
    a = json.loads(gzip.decompress(raw))
    counters = Counter()
    best, worst = {}, {}
    groups, inferred = set(),set()
    unpriced = []
    for path, digest, isolated, rows in a['files']:
        for ordinal, (known,*vals) in enumerate(rows):
            seen = [v for v in vals if v is not None]
            single = ordinal>=len(rows)-isolated
            counters['single_ok' if single else 'triples_'+str(len(seen))+'_ok']+=1
            if not seen:
                continue
            ids = {group_id(v) if v[1] is not None else known for v in seen}
            if len(ids)!=1 or None in ids:
                unpriced.append([path,ordinal])
                continue
            n = ids.pop()
            if known is None:
                inferred.add(n)
            sides = [D(v[0]) for v in seen]
            assert min(sides)>0 and all(l*l>=n-D('1e-12') for l in sides)
            counters['score_side_ok' if known is None else 'side_only_ok'] += len(sides)
            key = (min(sides),path,ordinal)
            best[n]=min(key,best.get(n,key))
            if len(seen)==3:
                groups.add(n)
                key = (max(sides),path,ordinal)
                worst[n]=min(key,worst.get(n,key))
    info = dict(counters)
    info.update(files_scanned=sum(row[0] for row in a['scanned'].values()),
                files_matched=len(a['files']), unique_scored_n=len(inferred),
                unique_any_n=len(best),unique_all_three_n=len(groups),unpriced=unpriced)
    for name,rows in [('any',best),('all_three',worst)]:
        n = max(rows,key=lambda j:base[j]-rows[j][0])
        info[name+'_largest_side_edge']=[n,str(base[n]-rows[n][0]),*rows[n][1:]]
        info[name+'_material_n']=[j for j in rows if base[j]-rows[j][0]>D('1e-9')]
    return info, best, worst


def targets(n):
    k = isqrt(n)
    r = n-k*k
    for j in range(k,32):
        for m in range(j*j+1, min(1000,j*j+r)+1):
            yield m,j-k


def compound(base,rows):
    # Optimistic: use the better of the recorded S13 scalar and each
    # matched candidate. Include all omissions; take a min per target.
    offer = {}
    for n,original in base.items():
        side = min(original,rows[n][0]) if n in rows else original
        if n==isqrt(n)**2 or side>=isqrt(n)+1:
            continue
        for m,t in targets(n):
            change = base[m]-(side+t)
            if change>0 and (m not in offer or change>offer[m][0]):
                offer[m]=(change,n,t)
    return dict(unique_positive=len(offer),
                gain_upper=pretty(sum(ceil_ratio(v[0],m) for m,v in offer.items())),
                largest=[[n,m,t,str(d)] for m,(d,n,t) in
                         sorted(offer.items(),key=lambda x:-x[1][0])[:5]])


def thresholds(base):
    # Pure arithmetic sensitivity, with a hypothetical common side saving
    # at each S13 root already strictly better than its fallback grid.
    # No claim that any of these reductions is physically attainable.
    single = []
    for n,l in base.items():
        if n==isqrt(n)**2 or l>=isqrt(n)+1:
            continue
        gain = sum(ceil_ratio(max(D(0),base[m]-(l+t)+D('.00512')),m)
                   for m,t in targets(n))
        single.append((gain,n))
    q,n = max(single)
    assert q<5*10**22
    # Upper-amplification factor for a normalized direct tolerance of 1e-8:
    # numerator sqrt((k+1)^2-1) rounded up; denominator sqrt(n) rounded down.
    amp = sum(-((-(ROOT[(isqrt(m)+1)**2-1]+1)*Q)//ROOT[m])
              for m in base if isqrt(m)**2!=m and isqrt(m)<31)
    # The last band has N<=1000 in this competition.
    amp += sum(-((-(ROOT[1000]+1)*Q)//ROOT[m]) for m in range(962,1001))
    return dict(subgrid_roots=len(single), hypothetical_side_reduction='0.00512',
                largest_one_root=n, largest_one_root_gain_upper=pretty(q),
                normalized_tolerance_factor_upper=str(D(amp)/Q))


def main():
    base=read(sys.argv[1])
    info, any_route, all_three = records(base)
    result={'scalar_table':S13,'ledger':LEDGER,'metadata':info,
            's13_only':compound(base,{}),'plus_any_route':compound(base,any_route),
            'plus_all_three':compound(base,all_three),'sensitivity':thresholds(base)}
    bound=D(result['plus_any_route']['gain_upper'])+D('1e-8')*D(
        result['sensitivity']['normalized_tolerance_factor_upper'])
    result['conditional_legacy_plus_any_upper']=str(bound)
    assert bound < D('.00001')
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
