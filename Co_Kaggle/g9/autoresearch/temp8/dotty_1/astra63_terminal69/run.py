"""Four-seat lower seam exchange with independent full-reset exclusion."""
from .freeze import *
ROLES=(81,82,86,87)
MOVE=[tag.index(u)for u in ROLES]
HOST=np.delete(P,MOVE,axis=0)
BOX=8.8272
def reseat(lap):
    # Rebuild with upright pairs on the two orthogonal outward normals of #80.
    x,y,a=H[tag.index(80)]
    c,s=np.cos(a),np.sin(a);h=.5*(1+c+s)
    yt=min(H[tag.index(t),1]for t in (79,48))-1
    xb=x+(h-c*(y-.5))/s
    xt=x+(h-s*(yt-y))/c
    row=np.array([[xt,yt,0],[xb,.5,0],[xb+1 if lap else C-.5,.5,0],[xt+1 if lap else C-.5,1.5,0]])
    assert abs(np.array([c,s])@(row[0,:2]-[x,y])-h)<1e-12
    assert abs(np.array([s,-c])@(row[1,:2]-[x,y])-h)<1e-12
    # Each outer role sits to the right of a different paid inner seat.
    assert (row[2:,0]-row[[1,0],0]>=1.-1e-12).all()
    assert (abs(row[2:,1]-row[[1,0],1])<1).all()
    Z=H.copy();Z[MOVE]=row
    assert sat_pairs(Z,Z,*np.triu_indices(68,1)).min()>-1e-10
    X=guarded(Z)
    assert np.array_equal(np.delete(X,MOVE,axis=0),HOST)
    assert int(np.sum(abs(X[:,2])>.01))==18
    return X,row

# Generic cell/SAT compatibility routines. Adapted from the earlier
# astra63_corner83 check; no prior geometry or grid constants imported.
def centers(H,N,Hs=.5):
    # The complete square, with final cells rounded out at upper/right walls.
    m=int(np.ceil(BOX*N));d=.5*np.sqrt(2)/N
    p=(np.arange(m)+.5)/N
    wy=np.minimum(p,BOX-p)
    clear=np.minimum(wy[None,:],wy[:,None])>=.5-d-1e-8
    for x,y,a,hx,hy in H:
        i=np.where(abs(x-p)<=1.6)[0]
        j=np.where(abs(y-p)<=1.4)[0]
        dx=p[i,None]-x;dy=p[None,j]-y
        def bound(nx,ny):
            h=dx*nx+dy*ny
            return abs(h)+hx*abs(nx)+hy*abs(ny)-Hs
        u=bound(np.cos(a),np.sin(a));v=bound(-np.sin(a),np.cos(a))
        sl=np.ix_(i,j)
        clear[sl]&=np.maximum(u,0)**2+np.maximum(v,0)**2>=(.5-d-1e-8)**2
    return clear

def cover(H,N=40,NA=64,points=None,mask=None,Hs=.5):
    xy=(np.argwhere(centers(H,N,Hs))+.5)/N if points is None else points
    t=np.arange(NA)*np.pi/(2*NA)
    a=np.pi/(4*NA);p=1/(np.cos(a)+np.sin(a))-1e-8
    c=np.cos(t);s=np.sin(t)
    h=c+s
    active=2*np.minimum(xy,BOX-xy).min(1)[:,None]+1/N>=p*h-1e-8
    for X in H:
        r=X[2];cr=np.cos(r);sr=np.sin(r)
        I=np.flatnonzero((abs(xy[:,0]-X[0])<1.42)&(abs(xy[:,1]-X[1])<1.42))
        if not len(I):continue
        d=xy[I]-X[:2];x=d[:,0,None];y=d[:,1,None]
        q=abs(np.cos(r-t))+abs(np.sin(r-t))
        def upper(nx,ny):
            v=x*nx+y*ny
            return abs(v)+X[3]*abs(nx)+X[4]*abs(ny)
        uv=np.maximum(upper(c,s),upper(-s,c))+h*(.5/N)-.5*p-Hs*q
        ab=np.maximum(upper(cr,sr),upper(-sr,cr))+(abs(cr)+abs(sr))*(.5/N)-Hs-.5*p*q
        active[I]&=np.maximum(uv,ab)>=-1e-8
    if mask is not None:active&=mask
    keep=active.any(1);xy=xy[keep];active=active[keep]
    if mask is not None:return xy,active,None,p,c,s,h,keep
    Q=abs(np.cos(t[:,None]-t[None,:]))+abs(np.sin(t[:,None]-t[None,:]))
    gap=np.array([np.min(Q[q],axis=0) for q in active])
    return xy,active,gap,p,c,s,h
def joint(xy,active,gap,p,c,s,h,N=40):
    edge=np.zeros((len(xy),len(xy)),bool)
    for i in range(0,len(xy),64):
        x=xy[i:i+64,None,0]-xy[None,:,0];y=xy[i:i+64,None,1]-xy[None,:,1]
        m=(abs(x)+1/N)**2+(abs(y)+1/N)**2
        e=m>=2-1e-8
        j,k=np.where((m>=1.-1e-8)&~e)
        for start in range(0,len(j),4000):
            u,v=j[start:start+4000],k[start:start+4000]
            x1=x[u,v,None];y1=y[u,v,None]
            dot=np.maximum(abs(x1*c+y1*s),abs(x1*s-y1*c))+h/N
            e[u,v]=np.any((dot>=.5*p*(1+gap[v])-1e-8)&active[u+i],axis=1)
        edge[i:i+64]=e
    edge|=edge.T
    return edge

def color(edge):
    # If N(i) subset N(j), map i to j. Neighborhoods are open,
    # hence this preserves every edge; there is no edge i-j.
    assert not edge.diagonal().any() and np.array_equal(edge,edge.T)
    piv=np.arange(len(edge))
    representative=piv.copy()
    E=edge;trace=[len(E)]
    while True:
        adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
        keep=[];mapping=np.empty(len(E),int)
        for i in np.argsort(-E.sum(1),kind='stable'):
            a=adj[i]
            target=next((k for k,j in enumerate(keep) if (a|adj[j])==adj[j]),None)
            if target is None:
                target=len(keep);keep.append(i)
            mapping[i]=target
        if len(keep)==len(E):break
        E=E[keep,:][:,keep];piv=piv[keep];trace.append(len(E))
        representative=mapping[representative]
    return E,representative,trace,piv


def proof(out,arms):
    # Relax all 64 retained poses simultaneously and independently.
    radius=.025;spin=1.5;hs=.45
    assert hs*(1+np.deg2rad(spin))+radius*np.sqrt(2)<.5
    k=32;angs=64
    ans=cover(np.c_[HOST,np.zeros((64,2))],k,angs,Hs=hs)
    e=joint(*ans,k)
    E,lab,trace,piv=color(e)
    assert len(E)==4 and E.sum()==4*3
    for v in range(4):
        index=np.flatnonzero(lab==v)
        assert not e[np.ix_(index,index)].any()
    cells=np.floor(ans[0]*k).astype(int)
    lookup={tuple(c):j for j,c in enumerate(cells)}
    mapping={}
    for name,X in arms.items():
        assert np.array_equal(np.delete(X,MOVE,axis=0),HOST)
        ids=[lookup[tuple(c)] for c in np.floor(X[MOVE,:2]*k).astype(int)]
        bins=np.rint(X[MOVE,2]*angs*2/np.pi).astype(int)%angs
        assert ans[1][ids,bins].all()and len(set(lab[ids]))==4
        mapping[name]=lab[ids].tolist()
    path=out/'classes.txt'
    path.write_text(''.join(f'{u} {v} {w}\n'for (u,v),w in zip(cells,lab)))
    return dict(released=ROLES,centers=radius,spin_degrees=spin,half_proxy=hs,
        hosts=len(HOST),side=BOX,grid=k,angle_bins=angs,classes_sha256=sha(path),
        trace=trace,classes=np.bincount(lab).tolist(),
        retained_center_bearings=int(ans[1].sum()),hard_labels_by_arm=mapping,
        total_cap=len(HOST)+4)
def main(out):
    frozen=freeze(out)
    assert frozen=='1c3063d80ab8d244451a52ec48ef0017ec88896fd203c550b7a85765e742c35d'
    arms={'held':P}
    note=dict(freeze=frozen,material=W,reference=L,exchange_order=ROLES,poses={})
    for name,lap in [('straight',False),('lapped',True)]:
        X,row=reseat(lap)
        data=verify(out/name,X);arms[name]=X
        data.update(nominal=row.tolist(),terminal_overlap_beyond_old_seam=(C-.5-row[2:,0]).tolist(),
                    nominal_seam=C-1,tilted=18,axis=50)
        note['poses'][name]=data
        print(name,data['v20']['side'],data['min_clearance'],data['terminal_overlap_beyond_old_seam'])
    note['joint_replacement']=proof(out,arms)
    print(note['joint_replacement'])
    path=out/'receipt.json'
    path.write_text(json.dumps(note,sort_keys=True,indent=2)+'\n')
    print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

