from evaluate import *
def risk_seq(x):
    G=x['G'];d=x['date'];first=False;age=999;out=[]
    for i,(g,day) in enumerate(zip(G,d)):
        if not i or day!=d[i-1]:first=False;age=999
        if not first and g[17]>0: first=True;age=0
        out.append((not first and (g[2]>.5 or g[3]>.5)) or age<12);age+=1
    return np.broadcast_to(np.array(out)[:,None],x['T'].shape)
def run():
    rows=load_cases()
    for r,dat in zip(rows,json.loads(IDX.read_text())['records']):
        with np.load(IDX.parent/dat['relative_npz'],allow_pickle=False) as f:r['G']=f['global_X'][:-2];r['date']=f['decision_time'][:-2].astype('datetime64[D]');r['risk']=risk_seq(r)
    res={};pooled=[]
    for cl in sorted(set(r['climate'] for r in rows)):
        src=[r for r in rows if r['climate']!=cl and int(r['id'][-2:])%3==0];ev=[r for r in rows if r['climate']==cl];ck=json.loads((D/(cl+'.json')).read_text());w=np.asarray(ck['w']);mu=np.array(ck['mu']);sd=np.array(ck['sd'])
        def preds(r):
            p=stream(std(r['Z'],mu,sd),r['base'],r['T'],w);return dict(P=p,y=r['Y'],b=r['base'],mode=r['mode'],risk=r['risk'],valid=r['valid'],op=r['opening'],on=r['on'])
        ca=[preds(r) for r in src];ev=[preds(r) for r in ev];alph=np.zeros((2,4));qs=np.zeros((2,4))
        for risk in range(2):
            for m in range(4):
                def masks(r):
                    return r['valid']&(r['risk']==risk)&(r['mode']==m)
                arms=[]
                for a in [0,.25,.5,.75,1]:
                    cum=[];accept=True;ns=0
                    for r in ca:
                        ii=masks(r);n=ii.sum()
                        if n<50:continue
                        ns+=1;y=r['y'][ii];b=r['b'][ii];d=r['P'][ii]-b
                        e=np.abs(b+a*d-y);f=np.abs(b-y)
                        accept&=all(j<=k+1e-12 for j,k in zip([e.mean(),*np.quantile(e,[.9,.99])],[f.mean(),*np.quantile(f,[.9,.99])]))
                        cum.append(e.mean())
                    if accept and ns:arms.append((np.mean(cum),-a))
                a=-min(arms)[1] if arms else 0;alph[risk,m]=a
                # conservative source pool and per building bound if >=50 rows. Source data not test.
                quant=[]
                for r in ca:
                    ii=masks(r)
                    if ii.sum()<50:ii=r['valid']&(r['risk']==risk)
                    if ii.sum()>=50:
                        q=np.abs(r['b'][ii]+a*(r['P'][ii]-r['b'][ii])-r['y'][ii])
                        quant.append(float(np.quantile(q,.95)))
                qs[risk,m]=max(quant)
        pool=[]
        for r in ev:
            i=r['valid'];v=lambda k:r[k][i];ri=v('risk').astype(int);m=v('mode');b=v('b');p=v('P');alphas=alph[ri,m];q=qs[ri,m];pool.append(dict(p=p,b=b,guard=b+alphas*(p-b),q=q,op=v('op'),on=v('on'),risk=ri,m=m,y=v('y'),weight=alphas))
        def met(rows):
            r={k:np.concatenate([p[k] for p in rows]) for k in rows[0]};o={}
            for s,i in [('all',r['m']>=0),('heat',r['m']==2),('cool',r['m']==3),('opening15',r['op']),('opening15_heat',r['op']&(r['m']==2)),('new_service',r['on']),('potential_open',r['risk']==1)]:
                o[s]={k:score(r['y'][i],r[k][i],r['q'][i] if k=='guard' else None) for k in ['b','p','guard']};o[s]['replaced_fraction']=float((r['weight'][i]>0).mean()) if i.any() else None
            return o
        res[cl]=dict(alpha=alph.tolist(),q=qs.tolist(),results=met(pool));pooled.extend(pool)
    res['all']=met(pooled);(D/'guard.json').write_text(json.dumps(res,allow_nan=False,indent=2))
if __name__=='__main__':run()
