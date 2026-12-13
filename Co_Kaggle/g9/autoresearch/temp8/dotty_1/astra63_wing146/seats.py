"""n146 support survey and deterministic partial-material witness preflight."""
import argparse,csv,hashlib,itertools,json,math,sys
import numpy as np
from pathlib import Path
from scipy.optimize import linprog
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap,exact
from autoresearch.temp8.dotty_1.contact_branches.branches import edges
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform

ROOT=Path(__file__).resolve().parent
def save(f,o):f.write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda t:t.tolist())+'\n')
def loadspec():return json.loads((ROOT/'scope.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def source():
    for f in (ROOT.parents[1]/'submission_13.csv',ROOT.parents[3]/'submissions'/'submission_13.csv'):
        if f.is_file():break
    assert sha(f)==loadspec()['input_sha256'],f
    rows=[]
    for r in csv.DictReader(f.open()):
        if r['n']=='146':
            assert len(rows)==int(r['square_id'])
            rows.append(tuple(r[k]for k in ('x','y','angle')))
        if len(rows)==146:break
    return rows

raw=source()
p=np.array(raw,float);t=wrap(p[:,2]);h=.5*(np.cos(t)+abs(np.sin(t)))
p[:,:2]-=np.min(p[:,:2]-h[:,None],axis=0)
L=float((p[:,:2]+h[:,None]).max());G=np.flatnonzero(abs(t)>.01)
i,j,g,signs,choice=edges(p);v=g.max(1)
W=L-loadspec()['width_decrease']
C=loadspec()['bridges']
F=[(a,b) for z in C for a,b in (z[:2],z[-2:])]
GG=np.array([v for z in C for v in z[1:4]])
AX=np.flatnonzero(abs(t)<.001)
TOP=np.array([16,17,18,29,31,32,42,43,46,56,65,124])
BOT=np.array([88,100,101,102,111,112,113,114,115,126,127,128])
def place(W):
 q=p.copy()
 for a in range(2):
  x=np.where(abs(((p[:,a]-.5+.5)%1)-.5)<.001,0,1)
  q[:,a]-=x*(L-W)
 q[94,0]=p[94,0]-.5*(L-W)
 q[G,:2]=p[G,:2]-.5*(L-W)
 return q
def cond(W, flags, posed=None, rad=.35, ids=GG,guard=1e-8):
 q=place(W) if posed is None else posed.copy()
 q[G,2]=t[G]
 vert={tuple(sorted(k))for k,m in zip(F,flags)if m}
 B=[];Y=[];lb=[];ub=[];note=[];dct={j:m for m,j in enumerate(ids)}
 for m in ids:
  lb.extend(np.maximum(q[m,:2]-rad,h[m]));ub.extend(np.minimum(q[m,:2]+rad,W-h[m]))
 for r in np.flatnonzero((v<2*rad+.3)&(np.isin(i,ids)|np.isin(j,ids)) & np.isin(i,np.r_[AX,ids]) & np.isin(j,np.r_[AX,ids])):
  a,b=i[r],j[r];k=choice[r,0];theta=t[[a,b][k//2]]+(k%2)*np.pi/2
  if (a,b) in vert:theta=np.pi/2
  u=np.array([np.cos(theta),np.sin(theta)])
  u*=np.sign((p[b,:2]-p[a,:2])@u)
  y=-.5*(1+abs(np.sin(t[a]-t[b]))+abs(np.cos(t[a]-t[b])))-guard
  row=np.zeros(2*len(ids))
  for l,d in ((a,1),(b,-1)):
   if l in dct:
    row[2*dct[l]:2*dct[l]+2]=d*u
   else:y-=d*q[l,:2]@u
  B.append(row);Y.append(y);note.append((a,b))
 ret=linprog(np.zeros(2*len(ids)),A_ub=np.asarray(B),b_ub=np.array(Y),bounds=list(zip(lb,ub)),method='highs',options={'presolve':False,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 return ret,ids,q,np.asarray(B),np.asarray(Y),note,lb,ub

def basis(D=None):
    q=place(W)
    return q,L,t,AX,raw

def polygon(q,w):
    corners=.5*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
    u=np.stack((np.cos(q[:,2]),np.sin(q[:,2])),axis=1)
    axes=np.stack((u,u[:,::-1]*[-1,1]),axis=1);pts=q[:,None,:2]+corners@axes
    i,j=np.triu_indices(len(q),1)
    A=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    a=pts[i]@A;b=pts[j]@A
    sep=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    span=(pts.max((0,1))-pts.min((0,1))).max()
    return dict(SAT=sep.min(),all_pairs=len(sep),wall=(w-span)/2,span=span)

def witness(D,flags,ids,name,width=W):
    # This is solely a feasibility check of the selected partial topology,
    # no width objective, no free orientation, and no fit of the complete n146.
    ret,ids,q,A,Y,note,lb,ub=cond(width,flags,rad=.349,ids=list(ids),guard=3e-8)
    if not ret.success:return dict(name=name,status=int(ret.status))
    assert np.max(A@ret.x-Y)<1.e-8
    q[ids,:2]=ret.x.reshape(-1,2)
    order=np.r_[AX,ids].astype(int)
    tile=q[order]
    z=polygon(tile,width)
    assert z['SAT']>-1.e-8 and z['wall']>-1.e-8
    repaired,d=repair_uniform(tile)
    r=exact(repaired,d,D,name);assert r['side']
    saved=np.loadtxt(D/r['csv'],delimiter=',',skiprows=1,usecols=(3,4,5))
    geom=polygon(saved,r['side'])
    assert geom['SAT']>0 and geom['wall']>=-5.e-13
    # Recenter the saved-byte geometry in the target chart, not at the original seed origin.
    rec=saved.copy()
    u=.5*(abs(np.cos(rec[:,2]))+abs(np.sin(rec[:,2])))
    rec[:,:2]+=.5*(width-(rec[:,:2]+u[:,None]).max(0)-(rec[:,:2]-u[:,None]).min(0))
    from_nom=rec[:,:2]-place(width)[order,:2]
    shift_a=np.max(abs(from_nom[:len(AX)]));shift_t=np.max(abs(from_nom[len(AX):]))
    assert shift_a<.00015 and shift_t<.35
    n=np.array([-np.sin(t[16]),np.cos(t[16])])
    switches=[]
    for (a,b),m in zip(F,flags):
        if not m:continue
        d=q[b,:2]-q[a,:2]
        switches.append(dict(pair=[a,b],projected_slack=d@n-.5-h[16],vertical_slack=d[1]-.5-h[16]))
    if switches and width==W:assert max(x['projected_slack'] for x in switches)<-.007
    return dict(name=name,stored_upright_shift=shift_a,stored_wing_shift=shift_t,labels=order,source_width=width,chosen_masks=flags,actual_switches=switches,
                max_wing_shift=np.max(abs(q[ids,:2]-place(width)[ids,:2])),
                posed=z,exact=r,stored=geom,status=0)

def main():
    D=Path(sys.argv[1]);D.mkdir(parents=True,exist_ok=True)
    survey=dict(sha=loadspec()['input_sha256'],spec_sha=sha(ROOT/'scope.json'),S13=routes(146,raw),nominal=L,target=W,
          true_width=polygon(p,L),walls=[[np.flatnonzero(p[:,a]-h<1e-8),np.flatnonzero(L-p[:,a]-h<1e-8)]for a in [0,1]],
          angular_groups=[(x,np.flatnonzero(abs(np.degrees(t)-x)<1.e-6))for x in np.unique(np.round(np.degrees(t),6))],
          contacts=np.c_[i[v<2e-8],j[v<2e-8],choice[v<2e-8]],top=TOP,bot=BOT,
          left_out_middle=np.setdiff1d(G,np.r_[TOP,BOT]))
    normal=np.array([-np.sin(t[16]),np.cos(t[16])])
    trig=np.sin(t[16])+np.cos(t[16])
    copies=[];q=place(W)
    for z in C:
        span=p[z[-1],:2]-p[z[0],:2]
        assert np.allclose(span,[10-L,L-9],rtol=0.,atol=2.e-10)
        need=3+trig
        links=[(p[b,:2]-p[a,:2])@normal-1-(.5*trig-.5)*(a in AX or b in AX) for a,b in zip(z,z[1:])]
        assert max(abs(u)for u in links)<1e-10
        copies.append(dict(bridge=z,normal_slacks=links,span=span,required=need,target_deficit=need-(q[z[-1],:2]-q[z[0],:2])@normal))
    survey.update(repeated_bridges=copies,normal=normal,closed_form_width=10+(3+np.sin(t[16]))/trig)
    save(D/'survey.json',survey)
    print('support',L,W,copies[0])
    traces=[]
    allwing=np.r_[TOP,BOT];fixed=[0]*8
    def test(flags,ids,name,width=W):
        rec=witness(D,flags,ids,name,width)
        traces.append(rec)
        print(name,len(ids)+len(AX),rec.get('exact',{}).get('side'),rec['status'])
        return rec
    # Matched capacity calibration at a tiny positive width clearance.
    r=test(fixed,allwing,'calibration133',L+2e-6);assert r['status']==0
    z=test(fixed,GG,'unswitched121');assert z['status']!=0
    for m in itertools.product((0,1),repeat=4):
        flags=[d for y in m for d in (1-y,y)]
        r=test(flags,GG,'switched'+''.join(map(str,m)))
        assert r['status']==0 and r['exact']['side']<L-.005
    # Nominal contacts force at least one removal per bridge; at most 129 in
    # the 133-seat diagnostic. The switches require losing at least one per
    # eight-label window, so at most 131. Realize both bounds.
    a=test(fixed,[x for x in allwing if x not in (18,46,88,128)],'normal129')
    b=test([0,1,0,1,1,0,1,0],[x for x in allwing if x not in (31,101)],'reset131')
    assert all(x['status']==0 and x['exact']['side']<L-.005 for x in [a,b])
    save(D/'receipt.json',dict(records=traces,score_offer=False,partial_only=True))
if __name__=='__main__':main()

