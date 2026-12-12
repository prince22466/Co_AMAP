"""Static rational count and sign checks only. No poses or search."""
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import sys


def require(ok):
    if not ok:
        raise ArithmeticError("failed count, strict sign or receipt provenance")


prior = "research_astra_construction/pins89/sealed/receipt.json"
pin = "592e69d09b47f9b15a2db806278e72fd532e2dbc3aab677f3c9a92c75d9a73b9"
incumbents = {"83": "9.63475764863109", "89": "9.94974746830584162055337884056661413652339888146311"}
if len(sys.argv)>1:
    raw = (Path(sys.argv[1])/prior).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==pin)
    old = json.loads(raw)["baseline"]
    require(all(F(old[n])==F(d) for n,d in incumbents.items()))

W = F("9.92")
delta = W-9
lo = F(3162277660168379,10**15)
hi = lo+F(1,10**15)
require(0 < lo < hi and lo*lo < 10 < hi*hi)
require(F(incumbents["83"])<W<F(incumbents["89"]))
Pmax = F("1.0541")
charge = F(".883")
require(1 < hi/3 < Pmax)
require(1 < 4/hi < 4/lo < 2)
require((4/hi-1)/F(".3") > charge and lo/3 > charge)
require(31/lo < W and W-30/hi < delta)

# C_j = A+B. The exact square-root interval pins every floor below.
def total(j, root):
    return W - j*root/3 - 3 + delta/3


for root in (lo,hi):
    C = total(5,root)
    require(F("5.868") < 3*C < F("5.869"))
    require(F("9.030") < 3*total(4,root) < F("9.031"))
    require(total(4,root) + F(8,3) < W)


def bank(x):
    require(x>=0)
    count = sum(int(x+F(i,3)) for i in range(9))
    require(count==9+3*int(3*x))
    return count


for balanced in (True,False):
    for bound in (lo,hi):
        C = total(5,bound)
        A = C/2 if balanced else F(".90")
        B = C-A
        u = A-delta/3
        require(u>0 and u+5*hi/3+10/lo < W)
        require((bank(A),bank(B)) == ((15,15) if balanced else (15,18)))

# Upper bounds for sorted available fractions after small positive phase.
small = (F(".011"),F(".345"),F(".678"))
require(all((F(".031")+F(".001")+i)/3 < small[i] for i in range(3)))
big = (F(1,3),F(2,3),F(1))
require(max(big)<Pmax)
tested = rejected_by_count = 0
detail = []
for ell in range(10):
    M = 18+3*ell
    fractions = sorted((small if ell==9 else big)*3,reverse=True)
    for q in range(10):
        tested += 1
        L = 40+M+q-89
        if L<0:
            rejected_by_count += 1
            continue
        require(0<=L<=5 and ell in (8,9))
        # If t distinct lines pay a nonzero loss, t<=L. Replacing
        # one free-line allowance with Pmax only enlarges the bound.
        U = L+sum(fractions)
        V = L*Pmax+sum(fractions[:9-L])
        need = q*charge
        require(min(U,V)<need)
        detail.append(dict(ell=ell,q=q,max_loss=L,
                           loss_sum=str(U),line_sum=str(V),required_above=str(need)))
require(tested==100 and rejected_by_count==91 and len(detail)==9)
require([(row["ell"],row["q"]) for row in detail
         if F(row["line_sum"]) >= F(row["required_above"])]==[(9,7)])

print(json.dumps(dict(prior=prior,prior_sha256=pin,s13=incumbents,
    W=str(W),control=[50,15,15],complementary=[50,15,18],five_row_cap=83,
    sqrt10_strict=[str(lo),str(hi)],P_strict_upper=str(Pmax),
    min_charge_strict=str(charge),one_incomplete_row_cases=tested,
    count_alone=rejected_by_count,remaining_checks=detail,
    incomplete_row_upper=88,metric_run=False),indent=2))
