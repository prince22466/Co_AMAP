"""Independent integer certificate for the 85-near-fixed-tile 109 upper and lower bounds."""
import csv,math,json,sys
from decimal import Decimal as D
from pathlib import Path
import numpy as np
from refit import checks
S=10**6; L=10999000; H=10000; T=705000; LOX=3480000; LOY=480000
def check(ok,why):
 if not ok: raise ValueError(why)
def run(path):
 rr=list(csv.DictReader(open(path)));check(len(rr)==109,'wrong witness count')
 bs=rr[:85]; vv=[(D(q['x']),D(q['y']),D(q['angle'])) for q in bs]
 check(all(abs(x)<=12 and abs(y)<=12 for x,y,a in vv),'large input coordinates could overflow')
 # The first 36 fixed squares have axis bearing; 49 are diagonals. Long published pi bounds
 # 3.14159265358979 < pi < 3.14159265358980 imply |a-pi/4| < 2e-14.
 check(all(a==0 for x,y,a in vv[:36]) and all(abs(a-D('.785398163397448'))<D('1e-14') for x,y,a in vv[36:]),'wrong bearing')
 # Align all tiny inscribed obstacles with those two ideal directions. Rounding the center
 # to an integer micron changes it by <0.71 micron; each proxy wall is inset by >=2 microns.
 # For diagonal obstacles S1=707103 implies their actual side 707103*sqrt(2)/S <.999996.
 check(2*707103**2<999996**2,'diagonal inner proxy'); check(2*T*T<S*S,'bin diameter')
 # Analysis domain fixed [0,L]^2: the already present tile positions are not free to move.
 # Any legal added square contains its radius-0.5 incircle.
 inds=np.arange((L+H-1)//H,dtype=np.int64)*H+H//2;u=inds[(inds+H//2>=S//2)&(inds-H//2<=L-S//2)]
 X,Y=np.meshgrid(u,u);x=X.ravel();y=Y.ravel();tot=len(x)
 # R=7080 microns upper-bounds radius of a 12,000 square cell: use integer tests.
 R=7080;check(2*R*R>=H*H,'invalid cell radius'); thr=(S//2-R-5000)**2
 for ix,(bx,by,a) in enumerate(vv):
  xx=int((bx*S).to_integral_value());yy=int((by*S).to_integral_value())
  dx=x-xx;dy=y-yy
  if ix<36:
   t=np.maximum(abs(dx)-499998,0)**2+np.maximum(abs(dy)-499998,0)**2; keep=t>=thr
  else:
   t=np.maximum(abs(dx+dy)-707103,0)**2+np.maximum(abs(dx-dy)-707103,0)**2; keep=t>=2*thr
  x=x[keep];y=y[keep]
 cover=np.zeros(len(x),bool);members=[]
 for swap in range(2):
  for rx in range(2):
   for ry in range(2):
    X,Y=(y,x) if swap else (x,y); X=L-X if rx else X; Y=L-Y if ry else Y
    lowx=X-H//2-LOX;highx=X+H//2-LOX;lowy=Y-H//2-LOY;highy=Y+H//2-LOY
    # The union has one lower-left, lower-right, upper-left box. A full grid cell
    # lies in the union if in bounding box and does not enter missing top-right box.
    ok=(lowx>=0)&(lowy>=0)&(highx<=2*T)&(highy<=2*T)&((highx<=T)|(highy<=T))
    cover|=ok;members.append(int(ok.sum()))
 check(cover.all(),'uncovered potential center cells: '+str(np.sum(~cover)))
 # Decimal certificate for box containment: bounding widths, independent of global side parser.
 # Every fixed or movable witness square has axis/bearing pi/4 within 2e-14; .707106782 safely
 # upper-bounds its axis projection radius under that tolerance.
 for row in rr:
  xx,yy,aa=[D(row[k]) for k in ('x','y','angle')]
  if aa==0:hw=D('.5')
  else:check(abs(aa-D('.785398163397448'))<D('1e-14'),'unexpected witness bearing');hw=D('.707106782')
  check(min(xx,yy,D('10.999')-xx,D('10.999')-yy)>=hw,'actual witness out of box')
 # Route explicitly through the unchanged decimal bytes, and additionally round trip/default.
 from autoresearch.common.metric_v20 import evaluate_single_puzzle
 er=[{'square_id':str(i),**r} for i,r in enumerate(rr)]
 ok,score,side,msg=evaluate_single_puzzle(109,er);check(msg=='ok' and D(side)<D('10.999'),'frozen exact file rejected')
 cr=checks(np.array([[float(r[k]) for k in ('x','y','angle')] for r in rr]));check(all(v['reason']=='ok' and D(v['side'])<D('10.999') for v in cr.values()),'parser replay')
 return dict(L='10.999',skeleton=85,max_tile_Hausdorff_motion='.005',counts={'initial_cells':tot,'retained_cells':len(x),'per_lobe':members,'uncovered':int(np.sum(~cover))},lobes=8,bins_per_lobe=3,bin_side='.705000',max_center_separation_squared='.99405',upper=109,attained=109,checks=cr,exact_frozen_side=side)
if __name__=='__main__':print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else 'pack_3_7_10.999.csv'),indent=2))
