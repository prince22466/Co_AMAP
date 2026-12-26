"""Model for historical native-on recovery at decision-time without access to future commands; weather-climate excluded."""
from recovery_eta import *
def main():
 ds=[build(r) for r in json.loads(P.read_text())['records']];out={}
 # Remove native ETA approximation (not needed), explicit next realized starting command and input course/action.
 # Features: gap, cold side, 11 public thermal channels, current tank; future controls are NOT in this model's inputs.
 cols=[0,1]+list(range(3,14))+[23]
 for c in set(x['climate'] for x in ds):
  tr=[u for u in ds if u['climate']!=c and int(u['scenario'][-2:])%3!=0]
  ca=[u for u in ds if u['climate']!=c and int(u['scenario'][-2:])%3==0];ev=[u for u in ds if u['climate']==c]
  cat=lambda r,k:np.concatenate([u[k] for u in r]);xt=cat(tr,'X')[:,cols];y=cat(tr,'ready');mu=xt.mean(0);sd=np.maximum(xt.std(0),1e-4);z=(xt-mu)/sd
  evx=cat(ev,'X')[:,cols];ey=cat(ev,'ready');cax=cat(ca,'X')[:,cols];cy=cat(ca,'ready')
  ck=dict(mu=mu.tolist(),sd=sd.tolist(),heads=[],features=['gap_K','is_cold']+['Tdiff295','dT5','cur_minus_measured','idle_minus_cur','slab_delta','slab_flux','outdoor_minus_measured','env_flux','last_thermal_kW','memory','sigma']+['measured_tank_K'])
  pv=[];pc=[]
  for h in HS:
   if len(np.unique(y<=h))<2:w=np.zeros(len(mu));b=40. if np.mean(y<=h)>.5 else -40.
   else:
    m=LogisticRegression(C=.25,max_iter=1000).fit(z,y<=h);w=m.coef_[0];b=m.intercept_[0]
   ck['heads'].append(dict(w=w.tolist(),b=float(b)))
   func=lambda X: 1./(1.+np.exp(-np.clip((X-mu)/sd@w+b,-40.,40.)))
   pv.append(func(evx));pc.append(func(cax))
  ck['gap_max_K']=float(np.quantile(xt[:,0],.99));ce=np.maximum.accumulate(np.array(pc).T,1); ve=np.maximum.accumulate(np.array(pv).T,1)
  med=lambda F:np.where((F>=.5).any(1),np.argmax(F>=.5,axis=1)+3,13)
  # Censors treated as at least 65 min. Abstain on slow/inaccurate priors by using diagnostic upper-delay quantile.
  err=np.maximum(0.,cy-med(ce));ck['delay_margin_steps']=float(np.quantile(err,.90,method='higher'))
  q=np.minimum(13.,med(ve)+ck['delay_margin_steps'])
  out[c]=dict(n=len(ey),geom_cases=len(ev),train_n=len(y),calibration_n=len(cy),median_mae_min=float(np.mean(abs(med(ve)-ey))*5),actual_within_pred_plus_margin=float(np.mean(ey<=q)),upper_delay_margin_min=5*ck['delay_margin_steps'],gap_max_K=ck['gap_max_K'],median_eta_min=float(np.median(med(ve))*5))
  (D/(c+'.wait.json')).write_text(json.dumps(ck))
 (D/'wait_oof.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
