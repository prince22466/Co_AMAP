"""Reconstruct the tied unturned donor on its observed integer/sqrt(2) lattice."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import sys, csv, io, json, hashlib
import numpy as np
from choose import align
from transfer import read
from transfer_patch import verify,group
from scipy.spatial import cKDTree
def lattice(src,out):
    with localcontext() as ctxt:
        ctxt.prec=80
        p=align(read(src,[291])[291]);s2=D(2).sqrt()
        table=[D(i)/2+D(j)*s2/4 for i in range(-10,51) for j in range(-23,24)]
        tree=cKDTree(np.array([float(x) for x in table])[:,None])
        d,i=tree.query(p[:,:2].reshape(-1,1));assert d.max()<3e-7,d.max()
        coords=[[table[j] for j in row] for row in i.reshape(-1,2)]
        source=verify(group(src,290),290);target=D(source['decimal']['side'])
        best=None;trials=[]
        for pad in [D('1e-15'),D('2e-15'),D('3e-15'),D('4e-15'),D('5e-15')]:
            for places in [16,17,20]:
                s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(['id','n','square_id','x','y','angle'])
                jnew=0
                for j,(row,a) in enumerate(zip(coords,p[:,2])):
                    if j==0:continue
                    center=(D(14)+D(5)*s2/2)/2
                    vv=[(v-center)*(1+pad) for v in row]
                    w.writerow([290*289//2+jnew,290,jnew,*[f'{v:.{places}f}' for v in vv], '0' if abs(a)<.1 else '0.785398163397448309615660845819875721'])
                    jnew+=1
                bb=s.getvalue().encode();ck=verify(bb,290)
                ok=all(z['reason']=='ok' for z in ck.values())
                r=dict(pad=str(pad),decimal_places=places,v20=ck,valid=ok)
                if ok:
                    worst=max(D(z['side']) for z in ck.values());r['worst_minus_original_exact']=str(worst-target)
                    if best is None or worst<best[0]:best=(worst,bb,r)
                trials.append(r)
        ans=dict(n=290,donor=291,removed=0,source=source,max_snap_residual=float(d.max()),trials=trials)
        if best:
            worst,bb,r=best;name='n290_algebraic_offer.csv' if worst<target else 'n290_algebraic_replay.csv'
            (out/name).write_bytes(bb);ans.update(best=r,sha256=hashlib.sha256(bb).hexdigest(),saved=name)
        (out/'algebra.json').write_text(json.dumps(ans,indent=2));print('algebra',ans.get('saved'),ans.get('sha256'),ans.get('best'),flush=True)
if __name__=='__main__':lattice(*map(Path,sys.argv[1:3]))
