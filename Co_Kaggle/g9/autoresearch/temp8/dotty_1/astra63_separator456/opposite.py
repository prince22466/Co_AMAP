"""Cross-check the SAME matched control using its opposite wall path."""
from .run import *
def opposite():
    row=np.flatnonzero((abs(A[:,1]-A[406,1])<.15)&(abs(A[:,2])<.1)&(A[:,0]>=A[406,0]-1e-6))
    row=row[np.argsort(-A[row,0])].tolist()
    assert len(row)==20 and row[-1]==406
    for t in row:contain(t,FLAT)
    for t,u in zip(row,row[1:]):
        x,y=coord(t,1),coord(u,1)
        assert abs(y[1]-x[1])+2*D<SIDE and y[0]-x[0]>2*D
    for t in [386,134]:contain(t,TILT)
    return row
def same_control(w,baseline=False):
    a,b,d,g=TILT
    P,X,Y,Q=scopes(3,w)
    # P = #136, X = #165, Y = #151, Q = #169 reflected via half turn.
    # Fixed TILT pair can only separate on U=(a,b) or V=(b,-a).
    ux=forced(P,X,FLAT,TILT)
    uy=forced(Y,Q,TILT,FLAT)
    u_room=sup(Q,a,b)+sup(P,-a,-b)-ux-uy
    assert -sup(Y,-a,-b)-sup(X,a,b)>0 and -sup(Y,-b,a)-sup(X,b,-a)>0
    M,H,E,B=[box(t,1)for t in (406,386,134,149)]
    M=(max(M[0],(39*SIDE-w)//2),max(M[1],(SIDE-w)//2),M[2],M[3])
    uh=forced(M,H,FLAT,TILT)
    ue=forced(H,E,TILT,TILT)
    Ue=-sup(M,-a,-b)+uh+ue
    Xe=F(w*d-SIDE*(a+b),2*d)
    Ve=(d*d*Xe-a*Ue)/b
    # Disk through each adjacent face midpoint forces >= SIDE transverse
    # center spacing, irrespective of the free #149 orientation.
    bounds=[]
    for src,dst in [(Y,B),(B,E)]:
        cap=max(sup(src,-f,-h)+sup(dst,f,h) for f,h in [(a,b),(-a,-b)])
        assert 2*cap<SIDE*d
        assert -sup(dst,-b,a)-sup(src,b,-a)>0
        bounds.append(float(F(cap,K*d)))
    v_room=Ve-2*SIDE*d+sup(X,-b,a)
    if baseline:
        assert u_room>=d*SIDE
    else:
        assert u_room<d*SIDE and v_room<d*SIDE
    return dict(max_U=float(F(u_room,d*K)),max_V=float(v_room/(d*K)),max_abs_tangents=bounds,
                required=SIDE/K,blocked=not baseline)

def crosscheck(out):
    packet=json.loads((out/'receipt.json').read_text())
    assert sha(out/'receipt.json')=='51463db2e00282ef4b6f6d472910e86177cbc644772e35915fd1abbb277eb8ef'
    second=dict(chain=opposite(),matched=MATCH,positive=same_control(WKEEP,True))
    for k,v in packet['proofs'].items():
        second[k]=same_control(v['width_integer'])
        print(k,second[k]['max_U'],second[k]['max_V'])
    path=out/'opposite.json'
    path.write_text(json.dumps(second,sort_keys=True,indent=2)+'\n')
    print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':
    crosscheck(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

