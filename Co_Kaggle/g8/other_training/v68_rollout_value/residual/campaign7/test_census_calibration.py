"""Mechanism tests for exact census identity, including a real empty stream."""
import csv
from datetime import datetime,timedelta
from pathlib import Path
import tempfile,json,unittest
import numpy as np
from census_calibration import AXES_SHA,C6_MODEL_SHA,NATIVE_SHA,HERE,digest,verify_census,calibrate
from score_policy import disagreement

def dump(p,v):p.write_text(json.dumps(v,allow_nan=False))

def menus(c,t=8):
    return [dict(split='train',case=c,tick=t,ahu='1',candidate_indices=[0,1,2],costs=[1.,1.001,2.],
                 phi=[[0.,0.],[-.5,-.5],[.5,.5]],native_index=0,command_aliases=['a','b','c'],min_gain_frac=.002)]

def fixtures(dest,empty='wg45'):
    manifest=HERE/'manifest.tsv';axes=HERE/'frozen/axes.json'
    pin=dict(phase='census',manifest_sha256=digest(manifest),axes_sha256=AXES_SHA,
             policy_set_sha256=None,line_report_sha256=None)
    dump(dest/'phase.json',pin);summary=dict(**pin,cases=[]);all_bytes=b''
    with manifest.open() as f:cases=[r for r in csv.DictReader(f,delimiter='\t') if r['phase']=='gradient']
    for r in cases:
        c=r['case'];dd=dest/c;dd.mkdir()
        start=datetime.fromisoformat(r['start']);win=datetime.fromisoformat(r['window_start'])
        fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime('10:05','%H:%M').time())
        tick=int((win-start).total_seconds()/300);end=int((fixed-start).total_seconds()/300)-1
        data=[] if c==empty else menus(c,tick)
        rec=dict(case=c,phase='census',split='train',scenario=r['scenario'],seed=int(r['seed']),
            manifest_sha256=pin['manifest_sha256'],axes_sha256=AXES_SHA,policy_set_sha256=None,macro_trace_sha256=None,
            notebook_sha256=NATIVE_SHA,c6_model_sha256=C6_MODEL_SHA,zero_nochange_ticks=0,rows=[],
            window_start_tick=tick,window_steps=24,full_end_tick=end,fixed_end_sim_clock=fixed.isoformat(),
            actual_start=start.isoformat(),pristine_parent_ticks=tick+24,end_tick=tick+24,native_projection_checks=len(data))
        # Deliberately use non-JSON native bytes to prove the calibrator does not read measured labels.
        (dd/'native_trace.jsonl').write_bytes(b'unreadable score\n'*(tick+24))
        (dd/'native_exogenous.json').write_bytes(b'unreadable exogenous score')
        (dd/'native_hook_log.jsonl').write_text(''.join(json.dumps(dict(changed=False,native=0,selected=0,tick=tick))+'\n' for _ in data))
        b=''.join(json.dumps(x)+'\n' for x in data).encode()
        (dd/'menu_census.jsonl').write_bytes(b);all_bytes+=b
        for filename,field in (('native_trace.jsonl','native_trace_sha256'),('native_exogenous.json','native_exogenous_sha256'),
                               ('native_hook_log.jsonl','native_hook_log_sha256'),('menu_census.jsonl','menu_census_sha256')):
            rec[field]=digest(dd/filename)
        dump(dd/'receipt.json',rec);summary['cases'].append(dict(case=c,receipt_sha256=digest(dd/'receipt.json')))
    (dest/'all_menus.jsonl').write_bytes(all_bytes);dump(dest/'summary.json',summary)
    return axes
class CensusTests(unittest.TestCase):
    def test_equal_weight_verified_empty_case(self):
        rr=menus('a')+menus('b')+menus('c')
        r=calibrate(rr,dict(a=1,b=1,c=1,d=0))
        self.assertEqual(r['zero_eligible_menu_cases'],['d'])
        self.assertTrue(any(x['fraction']>0 for q in r['trial_grid'] for x in q['per_arm']))
        for q in r['trial_grid']:
            for x in q['per_arm']:
                self.assertEqual(x['per_case']['d']['fraction'],0.)
                self.assertAlmostEqual(x['fraction'], .75*(sum(z['fraction'] for c,z in x['per_case'].items() if c!='d')/3))
        self.assertIsNone(r['menu_radius'])  # some signs/directions cannot change actual commands
        with self.assertRaises(ValueError):calibrate(rr,dict(a=1,b=1,c=1,d=1))
    def test_nonempty_weighting_and_thresholds_unchanged(self):
        rr=sum([menus(c) for c in ('a','b','c','d')],[])
        old=disagreement(rr,['a','b','c','d']);new=calibrate(rr,dict(a=1,b=1,c=1,d=1))
        self.assertEqual(old['menu_radius'],new['menu_radius'])
        for a,b in zip(old['trial_grid'],new['trial_grid']):
            self.assertEqual(a['eligible'],b['eligible'])
            for x,y in zip(a['per_arm'],b['per_arm']):self.assertAlmostEqual(x['fraction'],y['fraction'])
    def test_proven_empty_receipts_and_no_score_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);a=fixtures(d)
            rr,n,p=verify_census(d,a)
            self.assertEqual(len(rr),3); self.assertEqual(n['wg45'],0);self.assertEqual(len(p['cases']),4)
            self.assertGreater(p['cases']['wg45']['pristine_ticks'],24)
            # Changing an empty stream or receipt cannot pass digest verification.
            (d/'wg45'/'menu_census.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError):verify_census(d,a)
    def test_missing_receipt_and_tampered_combined_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);a=fixtures(d)
            canonical=d/'all_menus.jsonl';old=canonical.read_bytes();canonical.write_bytes(old+b'{}\n')
            with self.assertRaises(ValueError):verify_census(d,a)
            canonical.write_bytes(old);(d/'wg45'/'receipt.json').write_text('{}')
            with self.assertRaises(ValueError):verify_census(d,a)
    def test_outcome_or_duplicate_rejected(self):
        rr=menus('a')+menus('b')+menus('c');rr[0]['reward']=1.
        with self.assertRaises(ValueError):calibrate(rr,dict(a=1,b=1,c=1,d=0))
        del rr[0]['reward'];rr.append(rr[0])
        with self.assertRaises(ValueError):calibrate(rr,dict(a=2,b=1,c=1,d=0))
if __name__=='__main__':unittest.main()
