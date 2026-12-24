"""Receipt-aware label-free radius calibration, including verified zero-menu cases."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import numpy as np
from score_policy import DIRS, RADII, EPS, corrected, get_native, digest, weights, HERE

ALLOWED={'split','case','tick','ahu','candidate_indices','costs','phi','native_index','command_aliases','min_gain_frac'}
AXES_SHA='1391ba7130d37e74ca8bad645ec8ded5dad44fdff482d8afe55eeb80e26bdc12'
NATIVE_SHA='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
C6_MODEL_SHA='1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1'

def require(ok,why):
    if not ok:raise ValueError(why)

def verify_census(folder,axes_path,manifest=HERE/'manifest.tsv'):
    """Validate every receipt and actual menu bytes; do not deserialize native outcomes."""
    sha=digest(axes_path);require(sha==AXES_SHA,'wrong frozen C7 axes')
    pin=dict(phase='census',manifest_sha256=digest(manifest),axes_sha256=sha,policy_set_sha256=None,line_report_sha256=None)
    summary=json.loads((folder/'summary.json').read_text());phase=json.loads((folder/'phase.json').read_text())
    require(phase==pin and all(summary.get(k)==v for k,v in pin.items()),'wrong census phase/digest')
    with manifest.open() as f:cases=[r for r in csv.DictReader(f,delimiter='\t') if r['phase']=='gradient']
    names=[r['case'] for r in cases]
    require(len(names)==4 and names==[r['case'] for r in summary['cases']],'need all four exact manifest receipts in order')
    counts={};metadata={};joined=bytearray()
    for r,proof in zip(cases,summary['cases']):
        c=r['case'];dest=folder/c;receipt_path=dest/'receipt.json'
        require(proof['receipt_sha256']==digest(receipt_path),'census receipt digest mismatch: '+c)
        rec=json.loads(receipt_path.read_text())
        require(all(rec.get(k)==v for k,v in dict(case=c,phase='census',split='train',scenario=r['scenario'],
            seed=int(r['seed']),manifest_sha256=pin['manifest_sha256'],axes_sha256=sha,policy_set_sha256=None,
            macro_trace_sha256=None,notebook_sha256=NATIVE_SHA,c6_model_sha256=C6_MODEL_SHA,zero_nochange_ticks=0).items()),
            'unsupported census identity: '+c)
        require(not rec['rows'] and not (dest/'macro_trace.json').exists(),'census contains policy outcomes: '+c)
        start=datetime.fromisoformat(r['start']);win=datetime.fromisoformat(r['window_start'])
        fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime('10:05','%H:%M').time())
        tick=int((win-start).total_seconds()/300);end=int((fixed-start).total_seconds()/300)-1
        n=int(r['window_steps'])
        require(rec['window_start_tick']==tick and rec['window_steps']==n==24 and rec['full_end_tick']==end
                and rec['fixed_end_sim_clock']==fixed.isoformat() and rec['actual_start']==start.isoformat()
                and rec['pristine_parent_ticks']==rec['end_tick']==tick+n,'wrong native prefix coverage: '+c)
        # Attest the collector's existing original native artifacts byte-for-byte, never read their meter labels.
        for filename,field in (('native_trace.jsonl','native_trace_sha256'),('native_exogenous.json','native_exogenous_sha256'),
                               ('native_hook_log.jsonl','native_hook_log_sha256'),('menu_census.jsonl','menu_census_sha256')):
            require(rec[field]==digest(dest/filename),'census source digest mismatch: '+c+'/'+filename)
        with (dest/'native_trace.jsonl').open('rb') as f:require(sum(1 for _ in f)==tick+n,'native prefix count: '+c)
        raw=(dest/'menu_census.jsonl').read_bytes();joined.extend(raw)
        rr=[json.loads(line) for line in raw.splitlines() if line]
        hooks=[json.loads(line) for line in (dest/'native_hook_log.jsonl').read_bytes().splitlines() if line]
        require(len(hooks)==rec['native_projection_checks'] and len(rr)<=len(hooks),'native hook coverage mismatch: '+c)
        require(all(not z['changed'] and z['native']==z['selected'] and tick<=z['tick']<tick+n for z in hooks),
                'native projected selection diverged: '+c)
        require(all(set(z)==ALLOWED and z['case']==c and z['split']=='train' and tick<=z['tick']<tick+n for z in rr),
                'wrong label-free menu schema/source: '+c)
        counts[c]=len(rr)
        metadata[c]=dict(receipt_sha256=proof['receipt_sha256'],menu_sha256=rec['menu_census_sha256'],
                         actual_menu_rows=len(rr),native_hook_rows=len(hooks),pristine_ticks=tick+n,window_steps=n)
    canonical=(folder/'all_menus.jsonl').read_bytes()
    require(canonical==joined,'census combined bytes are not exact receipt-backed stream')
    rows=[json.loads(t) for t in canonical.splitlines() if t]
    return rows,counts,dict(summary_sha256=digest(folder/'summary.json'),phase_sha256=digest(folder/'phase.json'),
        combined_sha256=digest(folder/'all_menus.jsonl'),cases=metadata,
        pristine_ticks=sum(v['pristine_ticks'] for v in metadata.values()))

def calibrate(rows,counts):
    """Receipt counts include empty windows. Each fixed case has weight 1/4; zero menus contribute zero."""
    require(len(counts)==4 and all(isinstance(n,int) and n>=0 for n in counts.values()),'need four exact verified case counts')
    require(all(set(r)==ALLOWED and r['split']=='train' and r['case'] in counts for r in rows),'label-free training menu allowlist')
    require(len({(r['case'],r['tick'],r['ahu']) for r in rows})==len(rows),'duplicate native menu')
    percase={c:[r for r in rows if r['case']==c] for c in counts}
    require({c:len(rr) for c,rr in percase.items()}==counts,'incomplete receipt-backed menus')
    results=[]
    for rho in RADII:
        ds=[]
        for d in DIRS:
            for sign in (-1,1):
                details={}
                for c,rr in percase.items():
                    hit=[]
                    for r in rr:
                        ids=r['candidate_indices'];base=r['native_index']
                        require(get_native(ids,r['costs'],r['min_gain_frac'])==base and len(r['command_aliases'])==len(ids),'native alias/parity mismatch')
                        q=corrected(ids,r['costs'],r['phi'],sign*d,rho);alt=get_native(ids,q,r['min_gain_frac'])
                        hit.append(r['command_aliases'][ids.index(alt)]!=r['command_aliases'][ids.index(base)])
                    details[c]=dict(menu_rows=len(rr),command_changes=int(sum(hit)),
                                    fraction=float(weights(rr)@np.array(hit,float)) if rr else 0.)
                ds.append(dict(sign=sign,direction=d.tolist(),case_count=sum(r['command_changes']>0 for r in details.values()),
                    actual_command_changes=sum(r['command_changes'] for r in details.values()),
                    fraction=float(np.mean([r['fraction'] for r in details.values()])),per_case=details))
        fraction=float(np.mean([r['fraction'] for r in ds]))
        results.append(dict(menu_radius=float(rho),per_arm=ds,mean_changed_fraction=fraction,
            eligible=bool(all(q['case_count']>=2 for q in ds) and fraction<=.1+EPS)))
    selected=next((r['menu_radius'] for r in results if r['eligible']),None)
    return dict(menu_radius=selected,trial_grid=results,rows=len(rows),cases=list(counts),receipt_menu_counts=counts,
        zero_eligible_menu_cases=[c for c,n in counts.items() if not n],
        note='each predeclared case weighs one quarter including verified zero-menu cases; no fabricated rows; unchanged thresholds')
