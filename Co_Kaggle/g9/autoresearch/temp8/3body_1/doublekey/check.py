"""Exact generated control only. Coordinates represent (a+b/sqrt(2))/2."""
from dataclasses import dataclass
from itertools import combinations
@dataclass(frozen=True)
class Q:
    a:int=0
    b:int=0
    def __add__(self,x):return Q(self.a+x.a,self.b+x.b)
    def __sub__(self,x):return Q(self.a-x.a,self.b-x.b)
    def ge0(self):
        if self.a>=0:return self.b>=0 or 2*self.a**2>=self.b**2
        return self.b>=0 and self.b**2>=2*self.a**2
    def __abs__(self):return self if self.ge0() else Q()-self
def I(k):return Q(2*k,0)
d=Q(0,2);r=Q(0,1);u=Q(1)
def seat(x,y):return (x+u,y+u,False)
def host():
    return [seat(*xy) for xy in [(d,d),(I(1)+d,I(0)),(I(2)+d,I(0)),
              (I(0),I(1)+d),(I(1)+d,I(1)),(I(2)+d,I(1)),
              (I(0),I(2)+d),(I(1),I(2)+d),(I(2),I(2))]]
def frame(k,key):
    step=d if key else Q()
    leg=[seat(I(1+j)+step,I(0)) for j in range(k)]
    block=[seat(I(0),I(0))]+leg+[(y,x,f) for x,y,f in leg]
    if key:block.append((I(1)+r,I(1)+r,True))
    return block
def sat(a,b):
    x,y,f=a;X,Y,F=b
    p=x-X;q=y-Y
    h=(d if f else u)+(d if F else u)
    if (abs(p)-h).ge0() or (abs(q)-h).ge0():return True
    if not(f or F):return False
    s=(d if f else I(1))+(d if F else I(1))
    return (abs(p+q)-s).ge0() or (abs(p-q)-s).ge0()
def check(p,k):
    w=I(k)+d
    for x,y,f in p:
        h=d if f else u
        assert all((q-h).ge0()for q in (x,y,w-x,w-y))
    for a,b in combinations(p,2):assert sat(a,b),(a,b)
    return dict(n=len(p),pairs=len(p)*(len(p)-1)//2,walls=4*len(p),width=f'{k} + 1/sqrt(2)')
def main():
    assert __debug__
    seed=host()
    print('host',check(seed,3))
    for key in [False,True]:
        p=[(x+I(1),y+I(1),f) for x,y,f in seed]+frame(3,key)
        assert len(p)==16+int(key)
        print('keyed' if key else 'plain',check(p,4))
        w=I(5)+d
        p.extend((w-x,w-y,f) for x,y,f in frame(4,key))
        assert len(p)==25+2*int(key)
        print('keyed' if key else 'plain',check(p,5))
    h=Q(0,3)
    assert (h-I(1)).ge0() and h!=I(1)
if __name__=='__main__':main()
