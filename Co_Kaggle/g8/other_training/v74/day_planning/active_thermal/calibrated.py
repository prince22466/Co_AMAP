from evaluate import *
def anchor_data(rows):
    for r,dat in zip(rows,json.loads(IDX.read_text())['records']):
        with np.load(IDX.parent/dat['relative_npz'],allow_pickle=False) as f:
            X=f['X'][:-2];G=f['global_X'][:-2];pr=X[:,:,25:34]
            Z,_,_=design(X,G,pr,f['ahu_index']);r['Z']=Z
            r['valid'] &= np.isfinite(Z).all(-1)
            from guard import risk_seq
            r['G']=G;r['date']=f['decision_time'][:-2].astype('datetime64[D]');r['risk']=risk_seq(r)
    return rows
def main():
 rows=anchor_data(load_cases());out={};pool=[]
 for cl in sorted(set(r['climate'] for r in rows)):
    src=[r for r in rows if r['climate']!=cl];tr=[r for r in src if int(r['id'][-2:])%3];cal=[r for r in src if int(r['id'][-2:])%3==0];ev=[r for r in rows if r['climate']==cl];ck=fit(tr);w=np.asarray(ck['w']);mu=np.array(ck['mu']);sd=np.array(ck['sd'])
    def preds(r):
        Z=std(r['Z'],mu,sd)
        p0=stream(Z,r['base'],r['T'],np.zeros_like(w));ps=stream(Z,r['base'],r['T'],w)
        return np.stack((r['base'],ps,p0),-1)
    ca=[]
    for r in cal:
        valid=r['valid'];p=preds(r)[...,-1][valid];ca.append((r['risk'][valid],r['mode'][valid],np.abs(p-r['Y'][valid]),r['opening'][valid]))
    qs=np.zeros((2,4));qrisk=np.ones(4)
    for m in range(4):
        for risk in range(2):
            q=[]
            for ri,mode,err,op in ca:
                idx=(ri==risk)&(mode==m)
                if idx.sum()<50:idx=ri==risk
                q.append(np.quantile(err[idx],.95))
                rare=op&(ri==risk)&(mode==m)
                if rare.sum()<25:rare=op&(ri==risk)
                if rare.sum()<25:rare=op
                if rare.sum()>=25:q.append(np.quantile(err[rare],.95))
            qs[risk,m]=max(q)
    ck.update(interval=qs.tolist(),calibration=[v['id'] for v in cal],train=[v['id'] for v in tr]);(D/('calibrated-'+cl+'.json')).write_text(json.dumps(ck));rec=[]
    for r in ev:
        idx=r['valid'];m=r['mode'][idx];risk=r['risk'][idx];p=preds(r)[idx];rec.append(dict(P=p,y=r['Y'][idx],mode=m,op=r['opening'][idx],risk=risk,on=r['on'][idx],q=qs[risk.astype(int),m]))
    def agg(parts):
        a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};p=a['P'];y=a['y'];m=a['mode'];op=a['op'];on=a['on'];out={}
        for s,sel in [('all',np.ones(len(m),bool)),('off',m==0),('airflow',m>0),('heat',m==2),('cool',m==3),('opening15',op),('opening15_heat',op&(m==2)),('new_service',on)]:
            out[s]={k:score(y[sel],p[sel,i],a['q'][sel] if i==2 else None) for i,k in enumerate(['physics_proxy','source_prior','physics_prior'])}
        return out
    out[cl]=agg(rec);pool.extend(rec)
 out['all']=agg(pool);(D/'calibrated_oof.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
