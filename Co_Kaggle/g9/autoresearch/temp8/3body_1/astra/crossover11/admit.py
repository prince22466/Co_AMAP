"""Board bbc7bca: two predetermined n11 cold archive files, no other donors."""
import csv, io
from scipy.optimize import linear_sum_assignment
from tokens11 import *

PLAN=[
(1,25,465,'e98a7f0b5546ee8cff484a1c53c26761de46f56970e38e0d04bc4b0fb6f3579f',
'e2d3935d86b9430f96f4792a45c60ad537cc3faf53ab99676ff1bf4cc98c89de'),
(2,26,1300,'3bf40ecfdb224439b54e04ea71495e102b67713e824216fa297f6f72f28dd710',
'4454ebe90385d30117abd1e385a9198702fd8f24a658b7a6e766d9694c8ad4bb')]

def load(base,spec):
    mode,k,steps,initial,expected=spec
    m=json.loads((base/f'race_{mode}.json').read_text())[0]
    assert m['n']==N and m['best'][1]==k
    trial=[row for row in m['rows'] if row['k']==k][0]
    assert trial['steps']==steps and trial['start']==initial
    bb=(base/f'racebest_{mode}_11.csv').read_bytes()
    assert sha(bb)==expected==trial['newbest']['sha']
    v=verify(bb,N)
    assert all(t['reason']=='ok' for t in v.values())
    assert max(DD(t['side']) for t in v.values())==DD(m['best'][0])
    rows=sorted(csv.DictReader(io.StringIO(bb.decode())),key=lambda r:int(r['square_id']))
    assert len(rows)==N and {int(r['n']) for r in rows}=={N}
    q=np.array([[float(r[j]) for j in ('x','y','angle')] for r in rows])
    h=half(q[:,2,None])
    q[:,:2]-=((q[:,:2]-h).min(0)+(q[:,:2]+h).max(0))/2
    return q,dict(mode=mode,seed_k=k,solver_steps=steps,initial_sha=initial,source_sha=expected,v20=v)

def align(a,b):
    # Minimize physical squared center displacement over D4 and all matchings.
    best=None
    for mirror in (1,-1):
        for turn in range(4):
            q=b.copy();q[:,0]*=mirror
            if mirror<0:q[:,2]=np.pi-q[:,2]
            for _ in range(turn):
                q[:,:2]=q[:,[1,0]]*[-1,1]
                q[:,2]+=np.pi/2
            d=np.sum((a[:,None,:2]-q[None,:,:2])**2,axis=2)
            i,j=linear_sum_assignment(d)
            err=np.sqrt(np.mean(d[i,j]))
            if best is None or err<best[0]:
                best=err,q[j],mirror,turn,j
    rms,q,mirror,turn,j=best
    # Match the nearest physical local axis of each square modulo 90 degrees.
    q[:,2]=a[:,2]+(q[:,2]-a[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q,dict(rms=float(rms),mirror_x=mirror,quarter_turns=turn,B_for_A=j.tolist())

def main(src,o):
    a,u=load(src,PLAN[0]);b,v=load(src,PLAN[1])
    assert u['initial_sha']!=v['initial_sha']
    b,match=align(a,b)
    arms=[];events=[]
    for p,r in ((a,b),(b,a)):
        code=[];hits=[]
        for pair in PAIRS:
            i,j=pair;tok=parent_face(p,pair)
            gap=face_gap(p,pair,tok);assert gap>=-1e-10
            alt=face_gap(r,pair,tok)
            distance=float(np.linalg.norm(p[i,:2]-p[j,:2]))
            if distance<=1.70 and alt<-.0001:
                hits.append(dict(pair=pair,owner_axis_sign=tok,gap=gap,alternate=alt,distance=distance))
            code.append(tok)
        events.append(hits);arms.append(dict(bearings=p[:,2].tolist(),edge_codes=code))
    passed=match['rms']>=.04 and min(map(len,events))>=3
    decision=dict(board='bbc7bca',source=[u,v],matching=match,necessity_by_parent=events,
        counts=list(map(len,events)),gate=passed,cpu=time.process_time())
    if passed:
        bb=(json.dumps(dict(n=N,parents=arms),separators=(',',':'))+'\n').encode()
        (o/'codes.json').write_bytes(bb);decision['codes_sha']=sha(bb)
    (o/'admission.json').write_text(json.dumps(decision,indent=2)+'\n')
    print('rms',match['rms'],'necessary',decision['counts'],'gate',passed,'cpu',decision['cpu'])
    print('sides',[max(t['side'] for t in r['v20'].values()) for r in (u,v)])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
