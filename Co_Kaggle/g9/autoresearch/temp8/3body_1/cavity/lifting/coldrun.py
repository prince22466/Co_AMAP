from lab import *
from transfer_patch import verify,serialize
from decimal import Decimal as DD
import time,statistics
def init(k,n=11):
 r=np.random.default_rng(10800+k);xx,yy=np.meshgrid(np.arange(4)-1.5,np.arange(4)-1.5);z=np.c_[xx.ravel(),yy.ravel()]*1.12;ix=r.permutation(len(z))[:n];p=np.c_[z[ix]+r.uniform(-.012,.012,(n,2)),r.uniform(-.065,.065,n)];H=2*(abs(p[:,:2])+.5*(abs(np.cos(p[:,2:]))+abs(np.sin(p[:,2:])))).max()+.02;assert viol(p,H)<-1e-4;return p
def enc(p):
 b=serialize(p);ck=verify(b,len(p));assert all(t['reason']=='ok' for t in ck.values()),ck;return b,ck,max(DD(t['side']) for t in ck.values())
def run(o,m):
 l=get(o);rows=[];best=None;n=11
 for k in range(24):
  p=init(k);z,vc,start=enc(p);p=np.ascontiguousarray(p);q=np.zeros_like(p);st=np.zeros(13);it=32768;t=np.zeros((it//256+2,3));T=time.perf_counter();l.run(p.ctypes.data,n,100556+xor(k),m,it,q.ctypes.data,st.ctypes.data,t.ctypes.data,len(t))
  # Collision and span checks are on actual, fully rigid best endpoint; no repair.
  bs,ck,v=enc(q);assert abs(float(v)-st[0])<2e-8;win=v<=DD('3.92')
  r=dict(k=k,input=hashlib.sha256(z).hexdigest(),start_side=str(start),v20_worst=str(v),gate=bool(win),queries=int(st[1]),pair_hits=int(st[2]),wall_hits=int(st[3]),handoffs=int(st[4]),consecutive_nontrivial_handoffs=int(st[5]),enclosure_rejections=int(st[6]),moves_gt_1e_4rad=int(st[7]),maxvertex_arc_bound_total=st[8],enclosure_intervals=int(st[9]),maximum_bisection_depth=int(st[10]),guarded_accepted_arcs=int(st[11]),seconds=time.perf_counter()-T)
  if best is None or v<best[0]:
   best=v,k;(o/f'best_{m}.csv').write_bytes(bs);r['newbest']={'sha256':hashlib.sha256(bs).hexdigest(),'v20':ck,'trace':t[:int(st[12])].tolist()}
  rows.append(r);J=dict(mode=m,rows=rows,calibration_success=sum(x['gate'] for x in rows),count=len(rows),median=str(statistics.median(DD(x['v20_worst']) for x in rows)),best=[str(best[0]),best[1]]);(o/f'arm_{m}.json').write_text(json.dumps(J,indent=2))
  if k%4==3:print(m,k,J['best'],J['calibration_success'],r['seconds'],flush=True)
def xor(k):return (k+79831)*331
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
