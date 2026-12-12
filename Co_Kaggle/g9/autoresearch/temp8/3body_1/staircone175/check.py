"""Static signs and optional admitted n174 bank identification. No search."""
import csv
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
import sys


def need(ok):
    if not ok:
        raise ArithmeticError("invalid scalar or sign")


source_pin = "847d709485d303554837bb3de5dd77c931d53cd113f9f2cc378ae72caacee311"
old_pin = "24c6fdc28da95c0a1d5628a45caf68dd947910cc00d6ced1541010172a19a1ff"
s175 = "13.76405005154329512585279237800702076532558000112200"
L = F("13.707106781186560")
tol = F(21,2*10**15)

if len(sys.argv)>1:
    root = Path(sys.argv[1])
    raw = (root/"research_astra_construction/deflate85/sealed/receipt.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest()==old_pin)
    need(json.loads(raw)["baseline"]["175"]==s175)
    # Stop at the last source record, never read n175 geometry.
    with (root/"s13.csv").open("rb") as f:
        header = f.readline()
        rr = []
        for line in f:
            if line.split(b",",2)[1] == b"174":
                rr.append(line)
                if len(rr) == 174:
                    break
    data = header + b"".join(rr)
    need(hashlib.sha256(data).hexdigest()==source_pin)
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    need([int(r["square_id"]) for r in rows] == list(range(174)))
    uprights = {(F(r["x"]), F(r["y"])) for r in rows if F(r["angle"])==0}
    need(len(uprights)==158)
    tilted = [abs(F(r["angle"])) for r in rows if F(r["angle"])!=0]
    need(len(tilted)==16)
    # 3.14159<pi<3.14160, so distance to a diagonal is <.002 rad.
    need(all(any(abs(a-j*F(".7854"))<F(".001") for j in (1,3,5,7)) for a in tilted))
    z = (L-1)/2
    # Inward integer ranks i,j from each source corner.
    A = {(i-z,z-j) for i in range(12) for j in range(12-i)}
    banks = A | {(y,x) for x,y in A}
    need(len(A)==78 and len(banks)==156)
    distances = [min(max(abs(x-u),abs(y-v)) for u,v in uprights) for x,y in banks]
    need(max(distances)==tol and 2*tol<1)

# Uniform cone, staircase recess and pair signs.
T, C, R = F(".15"), F(".988"), F("1.397")
D, M, M0 = F(".77"), F(".373"), F(".177")
lo, hi = F(".70710"), F(".70711")
need(2*lo*lo<1<2*hi*hi and C*C*(1+T*T)<1)
need(R<2*lo*C and 1+D-R<=M and D-lo*C*(1-T)<=M0<M)
need(M<lo*C*(1-T))                            # signed bearing penalty
need(T*(2*hi+2*T*M)+2*M<2*lo)                # perpendicular, cone-cone
need(T*(1+hi+T*M)+D+M<lo+C)                  # perpendicular, mixed
need(1+lo-T*D>2*hi)                          # tangent, mixed
p = F(".4")
base = 1+R-(1+T)*M0
need(base-D>2*hi and base-(1-p)*D>1+hi)
near = 1+R-D-T*M
need(2*(R-D)>0 and near>2*hi)
need((1-p)*near+p*(1+R-(1+T)*M)>1+hi)
need((1+p)*D<4-4*hi and 4-2*D>2*hi)         # r=2
need(D<3*(1-hi))                             # r>=3
need(R-T*M>2-lo and hi<1)                    # endpoint signs
need(2+17*lo>13+D and 2+16*hi<13+lo)
need(156+19==175 and 156+18==174)
need(F("13.7639")<F(s175)<13+D)

# Literal-source reduction. Whole unit square is restored before rank proof.
eta = F(1,10**9)
amin, amax = (F("13.72")-L)/2,(13+D-L)/2
need(2*tol*tol<(eta/2)**2 and eta/2<amin<amax<F(".04"))
need((1-2*amin)/2 < (1-eta)/2)
print(json.dumps({
    "n174_header_and_records_sha256":source_pin,
    "bank_inventory":[78,78], "max_per_coordinate_mismatch":str(tol),
    "n175_incumbent":s175,"n175_geometry_read":False,
    "cone_abs_tan_max":str(T),"ideal_delta_range":["0","0.77"],
    "centered_literal_width_range":["13.72","13.77"],
    "channel_needed":19,"sharp_upper_on_literal_range":18,
    "score_offer":False,
}, indent=2))
