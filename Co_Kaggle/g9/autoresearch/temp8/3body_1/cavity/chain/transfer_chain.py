"""Generate tapes before either walk, run, and verify exact saved bytes."""
from walk import *
from scipy.spatial.distance import cdist

def tapes(p):
    p=align(p);n=len(p);dist=cdist(p[:,:2],p[:,:2]);ang=p[:,2]
    diff=abs(np.sin(2*(ang[:,None]-ang)))
    interface=np.flatnonzero(((dist<1.6)&(diff>.25)).any(1))
    # Pick four separated interfaces, starting nearest the bottom-left corner.
    seeds=[int(interface[np.argmin(p[interface,:2].sum(1))])]
    for _ in range(3):seeds.append(int(interface[dist[interface][:,seeds].min(1).argmax()]))
    all=[]
    for h,seed in enumerate(seeds):
        # A nearby loop of tiles, fixed at the original state in both arms.
        local=np.argsort(dist[seed],kind='stable')[:10]
        center=p[local,:2].mean(0); aa=np.arctan2(p[local,1]-center[1],p[local,0]-center[0])
        order=list(map(int,local[np.argsort(aa)]));start=order.index(seed)
        order=order[start:]+order[:start]
        if h%2:order=order[:1]+order[:0:-1]
        tape=[]
        for t,i in enumerate(order+[order[0],order[1]]):
            dest=p[order[(t-1)%len(order)],:2]
            # For an opening pick a nearby alternate contact, not a barely
            # changed copy. Subsequent redockings follow the previous vacancy.
            best=None
            anchors=[int(j) for j in np.argsort(np.linalg.norm(p[:,:2]-dest,axis=1))[:10] if j!=i and j!=order[(t-1)%len(order)]]
            for j in anchors:
                for k in range(4):
                    for turn in ([0,999] if t%2 else [999,-26,0]):
                        for off in [-.5,0,.5]:
                            m=(i,j,k,turn,off)
                            q=dock(p,m)
                            move=np.linalg.norm(q[i,:2]-p[i,:2])
                            if move<.45 or move>3.5:continue
                            aim=np.linalg.norm(q[i,:2]-dest)
                            # lightly prefer a change of orientation for interface
                            # exchange but do not consult any branch/score result.
                            shift=abs(np.sin(2*(q[i,2]-p[i,2])))
                            loss=aim-.12*shift
                            key=(loss,turn!=999,j,k,off)
                            if best is None or key<best[0]:best=(key,m)
            assert best is not None
            tape.append(best[1])
        all.append(dict(seed=seed,order=order,tape=tape))
    return all
def run(src,out):
    out.mkdir(exist_ok=True,parents=True)
    fx=json.loads((Path(__file__).parent/'fixture_tape.json').read_text())
    p=np.array(fx['p']);ft=fx['tape'];closure={}
    for arm,up in [('monotone',False),('diverse',True)]:
        row,b=walk(p,ft,up);closure[arm]=row;(out/f'control_{arm}.csv').write_bytes(b[1])
    assert float(closure['monotone']['best'])-float(closure['diverse']['best'])>.2
    (out/'control.json').write_text(json.dumps(closure,indent=2))
    n=132;p=read(src,[n])[n];source=group(src,n);ck=verify(source,n)
    tt=tapes(p);packed=json.dumps(tt,separators=(',',':')).encode();(out/'tapes.json').write_bytes(packed)
    print('precommitted tape SHA256',hashlib.sha256(packed).hexdigest(),flush=True)
    rows=[];best_seen={};best_legal={};archive={}
    for t,conf in enumerate(tt):
        for arm,up in [('monotone',False),('diverse',True)]:
            row,b=walk(p,conf['tape'],up,source,archive)
            row.update(tape=t,arm=arm);rows.append(row)
            if arm not in best_seen or b[0]<best_seen[arm][0]:best_seen[arm]=b
            legal=[DD(r['side']) for r in row['trace'] if r['status']=='legal']
            best_legal.setdefault(arm,[]).extend(legal)
            print(t,arm,len(legal),row['accepted'],row['best'],row['end'],flush=True)
    summ={}
    for arm,b in best_seen.items():
        relevant=[y for x in rows if x['arm']==arm for y in x['trace']]
        z=[x for x in relevant if x['accepted']]
        source_side=DD(ck['decimal']['side'])
        summ[arm]=dict(proposals=len(relevant),lp_calls=sum(r['lp_calls'] for r in relevant),legal=len(best_legal[arm]),
                       accepted=len(z),robust_graph_changes=sum(r['diverse'] for r in z),
                       uphill_accepted=sum(float(r['side'])>r['prior']+1e-6 for r in z),
                       best_proposed=str(min(best_legal[arm],default=DD('Infinity'))),best_including_start=str(b[0]),strict_gain=b[0]<source_side,
                       max_accepted_loss=str(max([DD(r['side'])-source_side for r in z]+[DD(0)])))
        if b[0]<source_side:(out/f'offer_{n}_{arm}.csv').write_bytes(b[1])
    import gzip
    (out/'nodes.json.gz').write_bytes(gzip.compress(json.dumps(archive,separators=(',',':')).encode(),mtime=0))
    from precision import polish
    near={}
    for arm in best_seen:
        raw=[r for x in rows if x['arm']==arm for r in x['trace'] if r['status']=='legal' and DD(r['side'])<DD(ck['decimal']['side'])+DD('.000002')]
        rhos={}
        for r in raw:
            dig=r['sha256']
            if dig in rhos:continue
            checks=[]
            for pad in [1e-10,1e-12]:
                v,_=polish(parse_nodes(archive[dig].encode()),pad)
                if v is None:continue
                val,bb,vk=v20(v)
                if val is None: continue
                checks.append(dict(pad=pad,side=str(val),v20=vk))
                if val<DD(ck['decimal']['side']): (out/f'offer_{n}_{arm}_{dig[:8]}.csv').write_bytes(bb)
            rhos[dig]=checks
        near[arm]=dict(qualifying=len(raw),unique_inputs=len(rhos),rechecks=rhos,
                        best=min((v['side'] for z in rhos.values() for v in z),key=DD,default=None))
    (out/'precision.json').write_text(json.dumps(near,indent=2))
    result=dict(n=n,source=ck,baseline_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),tape_sha256=hashlib.sha256(packed).hexdigest(),arms=summ)
    (out/'walks.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
