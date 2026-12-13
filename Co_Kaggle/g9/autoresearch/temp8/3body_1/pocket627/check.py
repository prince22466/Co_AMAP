"""One exact generated comparison. Never reads a layout or runs a solver."""
from fractions import Fraction as F
import itertools,json
assert __debug__
# In the full geometry (a,b) means (a + b/sqrt(2))/4.
def add(x,y):return (x[0]+y[0],x[1]+y[1])
def sub(x,y):return (x[0]-y[0],x[1]-y[1])
def ge(a,b):
    if a>=0:return b>=0 or 2*a*a>=b*b
    return b>=0 and b*b>=2*a*a
def modulus(z):return z if ge(*z) else (-z[0],-z[1])
def compare(z,h):return ge(z[0]-h[0],z[1]-h[1])
W=(54,68);Y=(27,34);C=(29,34);H=(-21,34);X=(29,-34)
def upright(i):return (4*i+2,0)
def nominal():
    p={}
    for i in range(17):
        for j in range(17):
            p['D',i,j]=(add(C,(0,4*(i+j-16))),add(Y,(0,4*(i-j))),1)
    for name in ('SW','NW','SE','NE'):
        count=13 if name[-1]=='W' else 12
        for i in range(count):
            for j in range(count-i):
                x=upright(i);y=upright(j)
                if name[-1]=='E':x=sub(W,x)
                if name[0]=='N':y=sub(W,y)
                p[name,i,j]=(x,y,0)
    return p
def verify(p):
    bad=[];walls=0;pairs=0
    for x,y,t in p.values():
        half=(0,4) if t else (2,0)
        for q in (x,y,sub(W,x),sub(W,y)):
            assert compare(q,half)
            walls+=1
    for (a,(x,y,t)),(b,(u,v,s)) in itertools.combinations(p.items(),2):
        pairs+=1
        dx=sub(x,u);dy=sub(y,v)
        c=t+s;axis=(4-2*c,4*c)
        if compare(modulus(dx),axis) or compare(modulus(dy),axis):continue
        diag=(8-4*c,4*c)
        if c and (compare(modulus(add(dx,dy)),diag) or compare(modulus(sub(dx,dy)),diag)):continue
        bad.append([a,b])
    return dict(count=len(p),walls=walls,pairs=pairs,overlaps=bad)
def cap():
    # Strict rational enclosures, including the two notch locations.
    lo,hi=F(70710678,10**8),F(70710679,10**8)
    assert 2*lo*lo<1<2*hi*hi
    HL=(-21+34*lo)/4;HU=(-21+34*hi)/4
    XL,XU=2-HU,2-HL
    assert F('.760')<HL<HU<F('.761') and F('1.239')<XL<XU<F('1.240')
    assert hi<HL and XL+2*lo-F('.5')>2
    # Four-seat features: center two span [0,2] × [-1/2,1/2];
    # outer two span [1,2] × [H,H+1] and its reflection.
    assert add(X,H)==(8,0)
    # At t>=.4 a disk test point (-.34,+.365) lands in the wing.
    assert F('.34')**2+F('.365')**2<F('.25')
    assert F('.4')+F('.365')>HU and F('.5')+F('.365')<1
    # The d-height slice touches a disk of half-width >=d/2 when
    # d/2 <= t <= 3d/2. Above that take the (+d/2, -d/2) disk point.
    assert hi/2<F('.4') and XU+hi/2<F('1.594')
    assert F('2.5')-lo<F('1.8') and F('1.594')<F('1.8')
    assert (F('1.8')-F('1.34'))**2 + (HU+F('.5')-F('.4'))**2<1
    # Middle triple horizontal distances lower bound. On [0,.4],
    # sqrt(1-(.4+t)^2) is concave, hence dominates this affine function.
    assert F('.6')**2+F('.8')**2==1
    for t in (F('0'),F('.4')):
        assert 0<F('.90')-F('.75')*t and (F('.90')-F('.75')*t)**2+(F('.4')+t)**2<=1
    assert XU+hi<2 and XU+hi/2<F('1.7')
    # No five: each wing <=1, middle <=2.
    return dict(wing_each=1,middle=2,maximum=4)
def main():
    p=nominal();a=verify(p);t=('SW',0,12);u=('NW',0,12)
    assert a['count']==627 and a['overlaps']==[[t,u]]
    old=verify({k:r for k,r in p.items() if k!=t})
    assert old['count']==626 and not old['overlaps']
    drop=[t,u,('SW',1,11),('NW',1,11),('D',0,0)]
    q={k:r for k,r in p.items() if k not in drop}
    assert len(q)==622
    q['newL']=(upright(0),Y,0);q['newR']=(upright(1),Y,0)
    q['newS']=(upright(1),sub(Y,add(H,(2,0))),0)
    q['newN']=(upright(1),add(Y,add(H,(2,0))),0)
    assert q['newS']==p['SW',1,11] and q['newN']==p['NW',1,11]
    revised=verify(q)
    assert revised['count']==626 and not revised['overlaps']
    print(json.dumps(dict(width='13.5+17/sqrt(2)',nominal=a,one_deleted=old,
            retained=622,pocket=cap(),changed=revised),indent=2,sort_keys=True))
if __name__=='__main__':main()
