"""Exact contact-event reduction and a two-objective sliding-frontier DP."""
import hashlib, json, math, sys, time
from pathlib import Path
from decimal import Decimal
import numpy as np
from transfer_patch import serialize,verify

BOARD='1453a4277f46b07c95045126eb7a8643964d3b78'
BEARINGS=[(1,1,0),(21,20,29),(55,48,73),(4,3,5),(15,8,17),(12,5,13)]
ROWS=range(-7,8)
SCALE=10**6
G=1+3e-8
sha=lambda b:hashlib.sha256(b).hexdigest()

class Q:
    """(a+b√2)/chart.den; fixed common denominator for each chart."""
    __slots__=('a','b')
    def __init__(self,a,b=0):self.a=a;self.b=b
    def __add__(x,y):return Q(x.a+y.a,x.b+y.b)
    def __sub__(x,y):return Q(x.a-y.a,x.b-y.b)
    def __neg__(x):return Q(-x.a,-x.b)
    def __eq__(x,y):return x.a==y.a and x.b==y.b
    def __lt__(x,y):
        a=x.a-y.a;b=x.b-y.b
        if b==0:return a<0
        if b>0:return a<0 and a*a>2*b*b
        return a<=0 or a*a<2*b*b
    def __hash__(x):return hash((x.a,x.b))
    def ratio(x,p,q=1):
        a=x.a*p;b=x.b*p
        assert a%q==0 and b%q==0
        return Q(a//q,b//q)
    def root(x):return Q(2*x.b,x.a)
    def pair(x):return [x.a,x.b]

class Chart:
    def __init__(self,L,a,t,wide=False):
        self.spec=[L,a,t,wide]
        A,B,C=BEARINGS[a]
        self.den=8*SCALE*max(1,C*C*A*B)
        self.n=lambda k:Q(self.den*k)
        n=self.n
        self.W=n(9)+n(1).root().ratio(1,2) if wide else Q(self.den//SCALE*9676999)
        self.delta=self.W-n(9)
        if C:
            assert A*A+B*B==C*C
            self.c=lambda x:x.ratio(A,C); self.s=lambda x:x.ratio(B,C)
            self.ic=lambda x:x.ratio(C,A); self.isin=lambda x:x.ratio(C,B)
        else:
            self.c=self.s=lambda x:x.root().ratio(1,2)
            self.ic=self.isin=lambda x:x.root()
        self.angle=math.atan2(B,A)
        self.phase=n(t).ratio(1,4) if t<4 else (n(3)-self.c(self.W-n(8))-self.s(self.W-n(8))).ratio(1,2)
        self.supp=(n(1)+self.c(n(1))+self.s(n(1))).ratio(1,2)
        self.wall=(self.W-self.c(n(1))-self.s(n(1))).ratio(1,2)
        h=lambda i:max(L,min(9-L,i))
        point=lambda i,j:(n(2*i-1)-self.W).ratio(1,2)+self.delta.ratio(int(i>h(j)))
        self.up=[]
        for i in range(1,10):
            for j in range(1,10):
                x,y=point(i,j),point(j,i)
                self.up.append((x,y,self.c(x)+self.s(y),self.s(x)-self.c(y)))
    def f(self,x):return (x.a+x.b*math.sqrt(2))/self.den
    def intervals(self,j):
        v=self.n(j)+self.phase
        left=max(self.ic(-self.wall-self.s(v)),self.isin(-self.wall+self.c(v)))
        right=min(self.ic(self.wall-self.s(v)),self.isin(self.wall+self.c(v)))
        h=self.supp
        blocks=[]
        for k,(x,y,u,w) in enumerate(self.up):
            if not (w-h<v and v<w+h):continue
            lo=max(u-h,self.ic(x-h-self.s(v)),self.isin(y-h+self.c(v)))
            hi=min(u+h,self.ic(x+h-self.s(v)),self.isin(y+h+self.c(v)))
            if lo<hi:blocks.append((lo,hi,1<<k))
        return left,right,blocks
    def menu(self,j):
        left,right,blocks=self.intervals(j)
        best={0:(0,self.n(0))}
        count=ends=0
        for z in range(1,15):
            offset=self.n(z-1);last=right-offset
            if last<left:break
            events={left:[0,0],last:[0,0]}
            active=0
            for lo,hi,bit in blocks:
                lo=lo-offset
                if lo<left and left<hi:active|=bit
                if not(lo<left or last<lo):events.setdefault(lo,[0,0])[0]|=bit
                if not(hi<left or last<hi):events.setdefault(hi,[0,0])[1]|=bit
            def offer(mask,p):
                old=best.get(mask)
                if old is None or z>old[0] or z==old[0] and p<old[1]:best[mask]=(z,p)
            prev=None
            for p in sorted(events):
                if prev is not None:
                    offer(active,(prev+p).ratio(1,2));count+=1
                add,remove=events[p]
                active&=~remove
                offer(active,p);count+=1;ends+=1
                active|=add
                prev=p
        return [(M,z,p) for M,(z,p) in sorted(best.items())],count,ends
    def material(self,rows,manual=None):
        removed=0
        for j,z,p,m in rows:removed|=m
        keep=range(81) if manual is None else manual
        layout=[[self.f(self.up[k][0]),self.f(self.up[k][1]),0.] for k in keep if not (removed>>k)&1]
        a=self.angle;c=math.cos(a);s=math.sin(a)
        for j,z,p,m in rows:
            v=j+self.f(self.phase)
            for i in range(z):
                u=self.f(p)+i
                layout.append([c*u+s*v,s*u-c*v,a])
        return np.array(layout)
    def macro(self):
        # Explicit two controls, not inferred placements from DP.
        wide=self.spec[-1]
        selected=[]
        for k in range(81):
            i,j=divmod(k,9);i+=1;j+=1
            if wide:ok=i!=j or i==j==1 or i==j==9
            else:ok=(i+j<=4 or i+j>=16 or i-j>=3 or
                  (j-i>=2 and (i,j) not in ((1,3),(7,9))))
            if ok:selected.append(k)
        assert len(selected)==(74 if wide else 59)
        spec={0:(10,self.n(-9).ratio(1,2))} if wide else {j:(8,self.n(-7).ratio(1,2)) for j in (-1,0,1)}
        return self.material([(j,z,p,0) for j,(z,p) in spec.items()],selected)

def physical(p):
    assert np.isfinite(p).all()
    i,j=np.triu_indices(len(p),1)
    a=p[:,2];c=np.cos(a);s=np.sin(a);delta=a[i]-a[j]
    dx=p[i,0]-p[j,0];dy=p[i,1]-p[j,1]
    margins=np.maximum.reduce([abs(c[k]*dx+s[k]*dy) for k in [i,j]]+
         [abs(c[k]*dy-s[k]*dx) for k in [i,j]])-.5*(1+abs(np.cos(delta))+abs(np.sin(delta)))
    return dict(count=len(p),min_gap=float(min(margins)),
                side=float(2*np.max(abs(p[:,:2])+.5*(abs(c)+abs(s))[:,None])))

def emit(out,name,z,W,wide=False):
    nominal=physical(z)
    assert nominal['min_gap']>=-1e-10 and nominal['side']<=W+1e-10
    p=z.copy();p[:,:2]*=G
    raw=serialize(p);path=out/(name+'.csv');path.write_bytes(raw)
    v=verify(path.read_bytes(),len(p))
    r=physical(p)
    assert r['min_gap']>1e-9 and all(item['reason']=='ok' for item in v.values())
    if not wide:assert all(Decimal(item['side'])<=Decimal('9.677') for item in v.values())
    return dict(file=path.name,sha256=sha(raw),nominal=nominal,guard=r,v20=v)

def mask_witness(ch,rows):
    # Check nominal geometry of every selected run, including uprights that are excluded.
    allxy=np.array([[ch.f(x),ch.f(y)] for x,y,_,_ in ch.up])
    u=np.array([math.cos(ch.angle),math.sin(ch.angle)])
    v=np.array([u[1],-u[0]])
    h=.5*(1+sum(abs(u)));union=0
    for j,z,p,M in rows:
        mask=0
        for i in range(z):
            pos=(ch.f(p)+i)*u+(j+ch.f(ch.phase))*v
            diff=abs(np.column_stack([allxy-pos,(allxy-pos)@u,(allxy-pos)@v]))
            mask|=sum(1<<int(k) for k in np.flatnonzero(diff.max(axis=1)<h-1e-11))
        assert mask==M,(ch.spec,j,M,mask)
        union|=M
    return union

def dp(ch,budget):
    layers=[];stats=[]
    for j in ROWS:
        menu,n,ends=ch.menu(j)
        layers.append(menu);stats.append(dict(j=j,choices=len(menu),events=ends,evaluations=n))
    future=[0]*16
    for r in reversed(range(15)):
        future[r]=future[r+1]
        for m,z,p in layers[r]:future[r]|=m
    prev={0:(0,0,0)}
    backs=[];work=0
    result=dict(spec=ch.spec,den=ch.den,t=ch.phase.pair(),layers=stats,done=False)
    for r,menu in enumerate(layers):
        nxt={};back={}
        costs=[(m,z,z-m.bit_count(),m&future[r+1]) for m,z,p in menu]
        stats[r]['states_before']=len(prev)
        for k,(actual,base,truebase) in prev.items():
            kept=k&future[r+1]
            for a,(M,z,gross,M2) in enumerate(costs):
                if work>=2000000 or budget[0]>=50000000 or len(nxt)>10000 or (work%8192==0 and time.process_time()>78):
                    result.update(stop='cap',work=work);return result
                work+=1;budget[0]+=1
                gain=gross+(k&M).bit_count(); key=kept|M2
                t=actual+gain; b=base+gross; bt=truebase+gain
                old=nxt.get(key)
                if old is None:
                    if len(nxt)>=10000:
                        result.update(stop='states',work=work);return result
                    nxt[key]=(t,b,bt);back[key]=[(k,a),(k,a)]
                else:
                    better=t>old[0];bbetter=(b,bt)>old[1:]
                    if better or bbetter:
                        nxt[key]=(t if better else old[0],b if bbetter else old[1],bt if bbetter else old[2])
                        if better:back[key][0]=(k,a)
                        if bbetter:back[key][1]=(k,a)
        prev=nxt;backs.append(back)
        stats[r]['states_after']=len(prev)
    assert list(prev)==[0]
    result.update(done=True,work=work)
    for arm,name in enumerate(['shared','separate']):
        rows=[];key=0
        for r in reversed(range(15)):
            key,a=backs[r][key][arm];M,z,p=layers[r][a]
            rows.append((r-7,z,p,M))
        rows.reverse()
        mask=mask_witness(ch,rows)
        z=sum(row[1] for row in rows)
        actual=81+z-mask.bit_count()
        alt=81+sum(size-M.bit_count() for _,size,_,M in rows)
        assert actual==81+prev[0][arm*2]
        if arm:assert alt==81+prev[0][1]
        result[name]=dict(count=actual,charged_per_row=alt,tilted=z,deleted=mask.bit_count(),
                    runs=[[j,size,p.pair(),str(M)] for j,size,p,M in rows if size])
    return result

def material(ch,record):
    rows=[(j,z,Q(*p),int(m)) for j,z,p,m in record['runs']]
    z=ch.material(rows)
    assert len(z)==record['count']
    return z

def main(out):
    start=Chart(3,0,4);wide=Chart(1,0,0,True)
    base={}
    for ch,label in [(start,'hard83'),(wide,'wide84')]:
        base[label]=emit(out,label,ch.macro(),ch.f(ch.W),ch.spec[-1])
        print(label,base[label]['guard'],flush=True)
    (out/'controls.json').write_text(json.dumps(base,indent=2))
    budget=[1453008];charts=[]  # include the interrupted identical-prefix execution
    menu=[wide,start]+[Chart(L,a,t) for L in range(1,5) for a in range(6) for t in range(5) if (L,a,t)!=(3,0,4)]
    for i,c in enumerate(menu):
        r=dp(c,budget);charts.append(r)
        with (out/"progress.jsonl").open("a") as h:h.write(json.dumps(r,separators=(",",":"))+"\n")
        if not r['done']:
            print('CAP',r['spec'],r['work'],budget[0],flush=True);break
        print(i,c.spec,r['shared']['count'],r['separate']['count'],r['work'],budget[0],round(time.process_time(),2),flush=True)
        if i<2:
            assert r['shared']['count']>=84-i
            z=material(c,r['shared'])
            base['calibration'+str(i)]=emit(out,'calibration'+str(i),z,c.f(c.W),c.spec[-1])
    assert time.process_time()<83
    winners={}
    for arm in ['shared','separate']:
        ids=[i for i in range(1,len(charts)) if charts[i]['done']]
        if not ids:break
        k=max(ids,key=lambda i:charts[i][arm]['count'])
        z=material(menu[k],charts[k][arm])
        winners[arm]=dict(index=k,**emit(out,arm,z[:84],menu[k].f(menu[k].W)))
    report=dict(board=BOARD,controls=base,charts=charts,paired_transitions=budget[0],
                 winners=winners,cpu=time.process_time(),prior_prefix_transitions=1453008)
    (out/'result.json').write_text(json.dumps(report,separators=(',',':')))
    print('done',len(charts),budget[0],time.process_time(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
