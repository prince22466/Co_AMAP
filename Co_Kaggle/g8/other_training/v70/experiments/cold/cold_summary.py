"""Generate human-readable component comparisons from independent paired receipts."""
import json, pathlib, sys
p=pathlib.Path(__file__).parent
rows={}
for nb,src,tag in [('F2-add-pulse','base-fa2','pulse-fa2'),('F2-amortized-coast','base-fa2','coast-fa2'),('F2-water-reset','base-fa2','reset-fa2'),('F1-volume-coast','base-fa1','coast2-fa1'),('F1-committed-coast','base-fa1','coast3-fa1')]:
    if not (p/(tag+'.json')).exists() or not (p/(src+'.json')).exists():continue
    a,b=[json.loads((p/(s+'.json')).read_text()) for s in (src,tag)]
    assert all(a[k]==b[k] for k in ('scenario','config_sha','start','seed','steps','occupancy_hash'))
    def info(c):return dict(loss=c['mean_loss'],**c['components'],gas=c['meters']['gas_boiler'],electric=c['meters']['electric_total'],cold_room_steps=c['cold'],hot_room_steps=c['hot'],worst_cold_K=c['worst_cold'],worst_hot_K=c['worst_hot'])
    x,y=info(a),info(b);rows[nb]=dict(baseline=x,result=y,delta_pct={k:round(100*(y[k]/v-1),6) for k,v in x.items() if v},same_actions=a['action_hash']==b['action_hash'],triggers=b['decisions'],n=a['steps'],occupied_room_steps=a['occupied'],hashes=dict(baseline=a['sha256'],candidate=b['sha256'],config=a['config_sha'],occupancy=a['occupancy_hash']),case=a['scenario'],seed=a['seed'],start=a['start'])
(p/'cold_summary.json').write_text(json.dumps(rows,indent=2))
