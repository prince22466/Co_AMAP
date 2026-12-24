"""Descriptive actual-delivery comparison, post-action labels only, not a gate retuned to outcomes."""
import csv
import gzip

KEYS=('delivered_airflow_m3_s','delivered_outdoor_m3_s','delivered_reheat_W','delivered_airside_W')


def compare_service(base,candidate):
    def fresh():return {'rows':0,'changed_rows':0,'max_abs_delta':{k:0. for k in KEYS},
                         'delta_sums':dict.fromkeys(KEYS,0.),'outdoor_shortfall_room_steps':0,
                         'max_outdoor_shortfall_m3_s':0.}
    all_rows={'all':fresh(),'occupied':fresh(),'opening_hour_occupied':fresh()}
    with gzip.open(base/'room_trace.csv.gz','rt') as fa,gzip.open(candidate/'room_trace.csv.gz','rt') as fb:
        for a,b in zip(csv.DictReader(fa),csv.DictReader(fb),strict=True):
            for f in ('step','utc_end','room','occupants','heating_K','cooling_K','opening_hour'):
                if a[f]!=b[f]:raise ValueError('Unpaired service rows: '+f)
            delta={k:float(b[k])-float(a[k]) for k in KEYS}
            n=float(a['occupants']);scope=['all']
            if n>0:
                scope.append('occupied')
                if int(a['opening_hour']):scope.append('opening_hour_occupied')
            for p in scope:
                v=all_rows[p];v['rows']+=1;v['changed_rows']+=any(d!=0 for d in delta.values())
                for k,d in delta.items():v['max_abs_delta'][k]=max(v['max_abs_delta'][k],abs(d));v['delta_sums'][k]+=d
                short=max(0.,-delta['delivered_outdoor_m3_s'])
                v['outdoor_shortfall_room_steps']+=short>0;v['max_outdoor_shortfall_m3_s']=max(v['max_outdoor_shortfall_m3_s'],short)
    for v in all_rows.values():v['exact_delivery_parity']=v['changed_rows']==0
    return {'scopes':all_rows,'scope_note':'Exact numeric differences in actual native delivered airflow, outdoor airflow, coil watts and implicit airside watts. Not an additional post-hoc score threshold; earlier strict comfort and energy gates remain.'}
