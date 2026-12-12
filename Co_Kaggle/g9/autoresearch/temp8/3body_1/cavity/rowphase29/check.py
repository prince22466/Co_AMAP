"""Recheck immutable paired-site geometry, exact endpoints, and the preregistered stop."""
from rowfit import *
from refit import separating_axes
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
def readp(bb):
    return np.array([[float(r[k]) for k in ['x','y','angle']] for r in csv.DictReader(io.StringIO(bb.decode()))])
def graph(p):
    p=align(p);t=abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>np.deg2rad(5);i,j=np.triu_indices(29,1);u,h=separating_axes(p,i,j);g=(u*(p[i,:2]-p[j,:2])).sum(1)-h
    adj=np.zeros((29,29),bool);adj[i[g<1e-5],j[g<1e-5]]=True;adj|=adj.T.copy();ht=half(p[t,2,None]);L=length(p)
    return dict(tilted=int(t.sum()),tilted_edges=int(adj[t][:,t].sum()//2),tilted_components=int(connected_components(csr_matrix(adj[t][:,t]))[0]),tilted_touches_wall=bool(min((p[t,:2]-ht).min(),(L-p[t,:2]-ht).min())<1e-5),axis_edges=int(adj[~t][:,~t].sum()//2),mixed_edges=int(adj[t][:,~t].sum()))
def check(src,out):
    reg=json.loads((out/'registration.json').read_text());_,donor=read28(src)
    assert hashlib.sha256(donor).hexdigest()==reg['donor_sha']
    z=np.load(out/'seeds.npz');p,row=z['p'],z['row'];assert (row[0]==row[1]).all()
    assert hashlib.sha256(p.astype('<f8').tobytes()+row.astype('<i8').tobytes()).hexdigest()==reg['seed_sha']
    u=np.array([np.cos(np.deg2rad(-21)),np.sin(np.deg2rad(-21))]);v=np.array([-u[1],u[0]])
    delta=p[1,:,:,:2]-p[0,:,:,:2];same_axis=float(np.max(abs(delta[row[0]<0])));normal=float(np.max(abs(delta@v)))
    same_row=max(float(np.ptp((d[rr==k]@u))) for d,rr in zip(delta,row[0]) for k in np.unique(rr) if k>=0)
    assert same_axis==0 and normal<1e-12 and same_row<1e-12 and np.array_equal(p[0,:,:,2],p[1,:,:,2])
    profiles=[];arms=[];raw=[]
    spec=json.loads(gzip.decompress((out/'specs.json.gz').read_bytes()));ctrl=json.loads((out/'controls.json').read_text());pre=json.loads((out/'prefit.json').read_text())
    for arm in [0,1]:
        ck=verify((out/f'fixture_{arm}.csv').read_bytes(),5);assert ck==ctrl[arm]['v20']
        rec=pre[arm];bb=(out/f'prefit_{arm}.csv').read_bytes();assert verify(bb,rec['count'])==rec['v20'] and hashlib.sha256(bb).hexdigest()==rec['sha256']
        ar=json.loads((out/f'arm_{arm}.json').read_text());bb=(out/f'best_{arm}.csv').read_bytes();ck=verify(bb,29)
        assert all(t['reason']=='ok' for t in ck.values()) and ck==ar['best'][2] and hashlib.sha256(bb).hexdigest()==ar['best'][3]
        arms.append(dict(best=ar['best'][0],winner_index=ar['best'][1],sha256=ar['best'][3],graph=graph(readp(bb))))
        raw.append(json.loads(gzip.decompress((out/f'rows_{arm}.json.gz').read_bytes())))
    d=np.array([b['side']-a['side'] for a,b in zip(*raw) if a['side'] is not None and b['side'] is not None])
    for arm in [0,1]:
        i=arms[arm]['winner_index'];profiles.append(dict(i=i,prefit_squared_penalties=spec[i][3:5],locked_stages=raw[0][i]['stages'],free_stages=raw[1][i]['stages'],relative_phase_changes=[float((delta[i][row[0,i]==k]@u).mean()) for k in np.unique(row[0,i]) if k>=0]))
    x=dict(posthoc=True,target_geometry_accessed_by_this_experiment=False,arms=arms,matched_site_certificates=dict(axis_coordinate_delta=same_axis,max_row_normal_delta=normal,max_within_row_phase_difference=same_row),pairedbox=dict(n=len(d),free_better=int((d< -1e-6).sum()),ties=int((abs(d)<=1e-6).sum()),locked_better=int((d>1e-6).sum()),median_free_minus_locked=float(np.median(d))),winner_pairs=profiles,known_subgrid_fraction_posthoc=str((DD(6)-DD(arms[0]['best']))*DD('.9')/(DD(6)-DD(str(GATE)))),gate_met=any(DD(t['best'])<=DD(str(GATE)) for t in arms))
    (out/'checks.json').write_text(json.dumps(x,indent=2));print(x['pairedbox'],x['gate_met'])
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
