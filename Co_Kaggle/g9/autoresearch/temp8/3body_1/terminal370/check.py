"""One arithmetic certificate; no coordinates generated, no optimization."""
from fractions import Fraction as F

q = lambda x: F(x,1000)
lo, hi = F(70710678,10**8), F(70710679,10**8)
assert 2*lo**2 < 1 < 2*hi**2
W, h, X, Y = q(19720),q(720),q(3720),q(2720)
assert hi < h and W == 19+h and (X,Y)==(3+h,2+h)
assert W > 2+25*hi
assert 1+W-2-25*lo + 3*hi/2 < Y             # D1 contained for every slide
assert 1+lo/2-lo > 0 and 1+W-2-25*lo + F(51,2)*hi < W
assert 2*sum(19-i for i in range(1,19))+25+2 == 369
assert 1+1+2+1+1==6                         # cap, D1, SE outer band, SE and NW
assert q(1560) < F(1,2)+3*lo/2
assert W-F(3,2)-F(47,2)*lo < q(1603)
A,B = q(846),q(860)
assert 2*B==Y-1
assert (A-F(1,2))**2+(B-F(1,2))**2<F(1,4)
D = X-1-A
assert D==q(1874)
def far(start,stop): return max(q(1603)-start,stop-q(1560))
p,r = far(A,D),far(q(946),2*B)
assert (p,r)==(q(757),q(657))
assert abs(p-r)<lo and lo<p+r<2*lo     # far corner's distance to diamond < 1/2
assert q(946)**2+q(324)**2<1
p,r = far(A+q(324),D),far(q(702),2*B)
assert (p,r)==(q(433),q(901)) and p*p+r*r<1
assert q(702)**2+q(712)**2<1
assert q(324)+q(712)>D-A
print("6 legal; 7 empty-room control; 4 corner + 2 middle cap; 369-6+6=369")
