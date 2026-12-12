"""One rational arithmetic check. No unit centers, search or pose export."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path


def need(test):
    if not test:
        raise ArithmeticError("failed sign or identity")


def floor(v):
    return v.numerator // v.denominator


c, s = F(851,949), F(420,949)
P, t = 1/c, s/c
k, h, W = 21, 10, F("21.955")
delta = W-k
b = [9] + [5]*7 + [0]*13
need(c*c+s*s == 1 and len(b) == k and max(b)<h)


def verify(rho, expected):
    def f(j, x):
        return W + rho + (j-h)*P + (x-k)*t

    need(f(0, delta) >= 0 and 0 <= rho < t)
    # End heights of the upright columns, before integer rounding.
    top = [max(0,floor(W-f(h,i+1))) for i in range(k)]
    bot = [floor(f(b[i],W-1-i)) for i in range(k)]
    need(min(bot)>=0 and max(top+bot)<=k)
    # Only the interval endpoints matter for complete horizontal separation.
    for i, count in enumerate(top):
        for l, other in enumerate(bot):
            if max(i,W-1-l) < min(i+1,W-l):
                need(count+other <= W)
    rows = []
    for j in range(h):
        r = sum(bi>j for bi in b)
        z = floor((W-r-s)/c)
        need(z == (15 if j<5 else 22 if j<9 else 23))
        # One whole train, with least x = 0. No individual poses generated.
        free_x = W-r-(z*c+s)
        low_y, high_y = f(j,s), f(j+1,z*c)
        need(0 <= free_x < c and 0 <= low_y < high_y <= W)
        for i in range(k):
            if j < b[i]:
                need(z*c+s <= W-1-i)
            else:
                need(bot[i] <= f(j,W-1-i))
            if top[i]:
                need(f(j+1,i+1) <= W-top[i])
        rows.append([j,z,str(free_x),str(low_y),str(W-high_y)])
    totals = [sum(top),sum(bot),sum(row[1] for row in rows)]
    need(totals == expected)
    return dict(rho=str(rho), top=top, bottom=bot, train_clearances=rows,
                totals=totals, total=sum(totals), right_stop=str(f(9,W-1)))


control = verify(F(0), [90,158,186])
bevel = verify(F(".184"), [90,170,186])
need(bevel["bottom"][0]==21 and control["bottom"][0]==20)
need(bevel["total"] - control["total"] == 12)

# Fixed 23-tile terminal train, lower support intact, one upper clip.
need(W-1 < 23*c+s <= W < 24*c+s)
rho_max = t*(k-23*c)
hmax = floor((W-t*(k-delta)+rho_max)/P)
D = floor(delta*P-t+k*(P-1))
need(0 < rho_max < t and hmax == 10 and D == 2)
need(delta-t*(1-delta) < 1 and k*k+hmax*D+1 == 462)
data = Path(__file__).with_name("sides.json").read_bytes()
ref = json.loads(data)
need(ref["v"]==20 and F(ref["sides"]["446"]) < F(ref["sides"]["462"])
     < W < F(ref["sides"]["463"]))
print(json.dumps(dict(control=control, bevel=bevel, rho_max=str(rho_max),
                      family_upper=462, baseline_sha256=sha256(data).hexdigest(),
                      candidate_v20_replay=False),indent=2))
