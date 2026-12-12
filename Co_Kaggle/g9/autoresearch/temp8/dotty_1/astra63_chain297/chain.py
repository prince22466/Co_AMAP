"""Two exact terminal inventory filters for the owned n296 chain donor."""
from pathlib import Path
from fractions import Fraction as F
import csv,time,hashlib,json,sys
from itertools import product,combinations
from collections import Counter
BS=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for z in csv.DictReader(BS.open()):
    if z['n']=='296':
        assert int(z['square_id'])==len(raw)
        raw.append(tuple(z[k] for k in ('x','y','angle')))
    if len(raw)==296:break
assert len(raw)==296
S=10**9;W=17740000000;H=S//2;R=S//10
assert W>F('17.739455512004056')*S>F('17.734455512004056')*S
assert all(F(row[2])==0 for row in raw[:274])
assert all(F(row[2])==F('0.7853981633974483') for row in raw[274:])
P=[tuple(round(F(a)*S)+W//2 for a in row[:2])for row in raw]
def loc(q,k):
    return q if k==0 else (W-q[0],W-q[1])
def nearcorner(q,k,b):
    return max(loc(q,k))<=b
def assignments():
    D=2520000000
    ends=[[i for i,q in enumerate(P) if nearcorner(q,k,D)]for k in (0,1)]
    assert ends==[[135,152,273,294,295],[15,136,272,274,275]]
    free=set(ends[0]+ends[1]);refs={}
    for i,(x,y) in enumerate(P):
        if i in free:continue
        if i<274:
            if x<y:a,b=x,W-y
            else:a,b=W-x,y
            a=round(F(a-H,S))*S+H;b=round(F(b-H,S))*S+H
            refs[i]=(a,W-b)if x<y else(W-a,b)
        else:refs[i]=(x,y)
        u,v=refs[i];assert (x-u)**2+(y-v)**2<24000000**2
    assert len(refs)==len(set(refs.values()))==286
    return ends,refs
def boxcover(P,D):
    # A mover retains its inscribed disk; a new arbitrary unit needs nominal distance >= .9.
    trace=[];excess=[];depths=Counter()
    def check(a,b,c,d,I,dep):
        def hit(k):
            trace.append(k);depths[dep]+=1
        if b<=D and d<=D:hit(-1);return
        if a>=W-D and c>=W-D:hit(-2);return
        sub=[i for i in I if a-S<=P[i][0]<=b+S and c-S<=P[i][1]<=d+S]
        if b-a<=2*S and d-c<=2*S:
            for i in sub:
                x,y=P[i]
                sq=max(abs(x-a),abs(x-b))**2+max(abs(y-c),abs(y-d))**2
                if sq<(S-R-10)**2:
                    hit(i);excess.append((S-R)**2-sq);return
        assert dep<49,(a,b,c,d)
        if b-a>d-c:
            m=(a+b)//2
            check(a,m,c,d,sub,dep+1);check(m,b,c,d,sub,dep+1)
        else:
            m=(c+d)//2
            check(a,b,c,m,sub,dep+1);check(a,b,m,d,sub,dep+1)
    check(H,W-H,H,W-H,list(P),0)
    return dict(leaves=len(trace),depth_hist=sorted(depths.items()),smallest_disk_sq_excess=min(excess),
                terminal_leaves=[trace.count(-1),trace.count(-2)],tree=trace)
def tips():
    ends,refs=assignments()
    D=2520000000
    cover=boxcover(refs,D)
    h=914200000
    # h < sqrt(2)-1/2 = min_{a} (cos a + sin a - cos a sin a).
    assert (h+H)**2<2*S*S
    Y=3230000000;Z=2480000000
    assert (Y-D)**2>S*S//2 and Y<4*h
    base=W-14500000000;half=498000000
    posts=[];stops=[]
    for k in (0,1):
        pk={loc(q,k):i for i,q in refs.items()}
        a=[pk[(H+j*S,base)]for j in range(2)]
        b=[pk[(base,H+j*S)]for j in range(2)]
        posts.append(a+b)
        for j,i in enumerate(a):
            # vertical post: local x can move either way; local y <= base
            x,y=loc(refs[i],k)
            assert max(abs((j+1)*h-x-R),abs((j+1)*h-max(H,x-R)))<half
            assert y-R+half>Y
            assert loc(P[i],k)[1]+15000000<=base
        for j,i in enumerate(b):
            # horizontal post: local y can move either way; local x <= base
            x,y=loc(refs[i],k)
            assert max(abs(x-3*h),abs(x-R-3*h))<half
            assert y+R+half<Z
            assert loc(P[i],k)[0]+15000000<=base
        t=293 if k==0 else 276
        x,y=loc(refs[t],k)
        assert max((x-3*h)**2+(y-z)**2 for z in (Z,Y))<(H-R-10)**2
        stops.append(t)
    upper=2*(base-half)+Z-4*half
    assert upper<6*S
    return dict(removed=ends,remaining=len(refs),posts=posts,stops=stops,centers=refs,probe_spacing=h,
            chamber_limit=D,cutoff=Z,third_stop=Y,upper_chord_sum=upper/S,cover=cover,
            count_cap=len(refs)+2*(upper//S))
def inventory():
    # Entire bank positions unconstrained; reserve the footprint of just 20 spine roles.
    probes=[995000000,1990000000]+[2900000000+995000000*j for j in range(13)]+[15750000000,16745000000]
    assert len(probes)==17 and all(x+y==W for x,y in zip(probes,probes[::-1]))
    coords=[0]+probes+[W];gaps=[b-a for a,b in zip(coords,coords[1:])]
    assert max(gaps)<999000000
    marker=[-680000000,-510000000,-340000000,-170000000,21000000,170000000,340000000,510000000,680000000]
    m=999000000
    assert max(b-a for a,b in zip(marker,marker[1:]))<=191000000
    refs=list(range(275,295))
    def depth(x,y):
        # L1 depth in a true 45-degree diamond; 2-nanounit reserve for rounding.
        d=min(abs(x-P[i][0])+abs(y-P[i][1])for i in refs)
        assert 2*(d+2)**2<S*S
        return d
    pts=[];pcounts=[];limits=[]
    for k,x in enumerate(probes):
        if k in (0,16):slots=[W]
        elif k in (1,15):
            slots=[1750000000,W-2690000000]
            if k==15:slots.reverse()
            for y in [1750000000,2690000000]:
                u,v=loc((1990000000,y),int(k==15))
                i=294 if k==1 else 275
                for a,b in ((u,v),(v,u)):
                    d=abs(a-P[i][0])+abs(b-P[i][1])
                    assert 2*(d+2)**2<S*S
                    pts.append(d)
        else:
            slots=[x+marker[0],W-x-marker[-1]]
            for d in marker:
                pts.extend([depth(x,x+d),depth(x+d,x)])
        pcounts.append(sum(z//m for z in slots));limits.append([z%m for z in slots])
    assert pcounts==[17]+[16]*15+[17] and sum(pcounts)==274
    assert limits[0]==[757000000] and limits[1]==[751000000,65000000]
    assert max(x for z in limits[2:15]for x in z)<=234000000
    # Every square needs at least 2/(1+sqrt(2))>.828 chord over a bracketing pair;
    # across a .910 gap it needs >=1. At saturation only low-low or high-high can work.
    assert (2*S-828000000)**2>2*828000000**2
    assert max(x for z in limits for x in z)<828000000
    assert gaps[2]==gaps[-3]==910000000 and (gaps[2]+H)**2<2*S*S
    assert 757000000+65000000<828000000 and 751000000+234000000<S and 234000000*2<828000000
    upper=probes[0]+707107000;lower=probes[1]-707107000
    assert 2*707107000**2>S*S and 2*(upper-lower)**2<S*S
    assert 1750000000+707107000<W-upper
    # Independent diagonal tip stop phases: convex function max at rectangle corners.
    for y,c in product([1750000000,2690000000],[2000000000,2220000000]):
        assert 2*(abs(1990000000-c)+abs(y-c))**2<S*S
    return dict(probes=probes,offsets=marker,footprint_labels=refs,marks_checked=len(pts),
        marker_L1_slack_floor=707106780-max(pts)-2,capacity=pcounts,slacks=limits,
        saturation_boxes=[[lower,upper],[W-upper,W-lower]],max_near_axis_at_297=273)
def replay(out,write=False):
    a=tips();b=inventory()
    assert a['count_cap']==296
    print(a['remaining'],a['posts'],a['upper_chord_sum'],a['cover']['leaves'],a['cover']['terminal_leaves'])
    print(b['marks_checked'],b['marker_L1_slack_floor'],b['max_near_axis_at_297'])
    d=dict(source=SOURCE,W=W,S=S,tips=a,inventory=b)
    f=out/'proof.json';s=json.dumps(d,sort_keys=True,separators=(',',':'))+'\n'
    if write:out.mkdir(exist_ok=True,parents=True);f.write_text(s)
    else:assert f.read_text()==s
    print(hashlib.sha256(s.encode()).hexdigest())
if __name__=='__main__':replay(Path(sys.argv[1]),'--write'in sys.argv)

