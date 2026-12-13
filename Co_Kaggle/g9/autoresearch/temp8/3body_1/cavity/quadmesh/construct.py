"""Generate just one complementary step seam and its sealed control.
No coordinate inputs. Nominal formulas from the pinned quadmodule constructor.
"""
from fractions import Fraction as F
import math
from pathlib import Path
import sys

LAMBDA = F(10000007, 10000000)
Y = F(670, 39)
C, S = F(12, 13), F(5, 13)
H = (C+S)/2


def first():
    # The switch row for column j is j+1. Work with unguarded centers.
    g = 1-C
    v = (1+S*g)/C
    f0 = (C-S)*H
    for i in range(7):
        for j in range(7):
            if i <= j:
                yield H+j*C+i*g, H+j*S+i*v, 1
            else:
                x = F(2*j+1, 2)
                y = (f0+j+1-F(1,2)+H+S*x)/C + i-j-1
                yield x,y,0


def pair(height):
    a = list(first())
    b = [(6-x, height-y, t) for x,y,t in a]
    # The square is unchanged under a half-turn, including its SAT axes.
    return [(LAMBDA*x,LAMBDA*y,t) for x,y,t in a+b]


def write(dest, label, p):
    def row(k,x,y,t):
        angle = math.atan2(5,12) if t else 0
        return f'{k},{float(x):.17g},{float(y):.17g},{angle:.17g}\n'
    raw = 'square_id,x,y,angle\n'+''.join(row(k,*z) for k,z in enumerate(p))
    (dest/(label+'.csv')).write_text(raw)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    write(dest,'interlock',pair(Y))
    write(dest,'control',pair(Y+F(1,2)))
