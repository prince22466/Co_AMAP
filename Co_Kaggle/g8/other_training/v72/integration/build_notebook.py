"""Build independent V72 learned room-occupancy replacement from reviewed V71.

The corrected final V71 SHA is an explicit input; initial rollback reference
is accepted ONLY with --historical-pilot and cannot be named Version 72.
Only the actual adaptive vacancy call site and positive-occupancy EOD safety
are modified in the upstream cell; learned source/weights appended inertly.
"""
from pathlib import Path
import argparse,ast,base64,gzip,hashlib,json,re
HERE=Path(__file__).resolve().parent
INITIAL_REFERENCE='8047920f9e47e26515d3f9ae8b5548ece5f66846976dd3f8bc3aa4cb35abec66'
PROVISIONAL_REPAIRED_REFERENCE='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
SPEC_SHA='9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334'
FEATURE_SHA='f610cd4ae35c7c400c6ad6004154804eea81dd5aafed654794aed8e40465835f'
PHYSICAL_FEATURE_SHA='4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178'
FILTER_FORMAT='v72-learned-variable-support-filter-v1'
RELIABILITY_FORMAT='v72-filter-cross-fitted-reliability-v1'
OLD_RUNTIME_SHA='beb630a2f4c87dcde4bb787c956e12b124d78d41b08627089d59b5d2f91053e4'
OLD_MODEL_SHA='bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa'
LEGACY_BLOCK='''        if now and not empty and not eod_off and self.day_steps >= 84:
            cap = self._inferred_room_cap()
            if self.departures is None or not isinstance(self.departures, AdaptiveSafeOccupancy):
                self.departures = AdaptiveSafeOccupancy(n_z, room_cap=cap, headcount_guard=self.tail_safe, adaptive=self.adaptive_materials)
            vacant = self.departures.update(
                people, self.response.innovation, self.response.stable, room_cap=cap
            )
        else:
            self.departures = None
            vacant = np.zeros(n_z, dtype=bool)
'''
NEW_BLOCK='''        # V72: direct calibrated learned prediction at the actual room-vacancy call
        # site. No native departure count, fixed daily 84-tick gate or native mask.
        vacant = self._v72_predict_vacant(baseline, now, soon, people, empty, eod_off, n_z)
'''
LEGACY_EOD='        eod_off = bool(self.end_steps >= 12 and near_eve)'
NEW_EOD='''        # Positive or unknown headcount cannot justify an inferred early shutdown
        # within the public/overridden comfort schedule.
        eod_off = bool(self.end_steps >= 12 and near_eve and math.isfinite(people) and people == 0.)'''

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def modify_upstream(src):
    if src.count(LEGACY_BLOCK)!=1 or src.count(LEGACY_EOD)!=1:
        raise ValueError('Reviewed V71 target implementation changed; inspect exact replacement site')
    # Remove obsolete direct per-room departure matcher class; legacy earlier
    # versions are retained only for unchanged underlying nonadaptive fallback.
    start=src.index('class AdaptiveSafeOccupancy:');end=src.index('class AdaptiveBuildingActor(PredictiveActor):',start)
    src=src[:start]+'# V72 per-room occupancy is learned (see occupancy_overlay.py), not AdaptiveSafeOccupancy.\n\n'+src[end:]
    src=src.replace(LEGACY_BLOCK,NEW_BLOCK).replace(LEGACY_EOD,NEW_EOD)
    assert LEGACY_BLOCK not in src and 'AdaptiveSafeOccupancy(' not in src and 'class AdaptiveSafeOccupancy:' not in src
    return src

def strip_source(path,imports):
    """Remove only exact top-level internal dependency imports (including multiline)."""
    source=Path(path).read_text()
    if imports and imports[0].startswith('from '):
        modules={x.split()[1] for x in imports}
        lines=source.splitlines(keepends=True)
        for node in ast.parse(source).body:
            if isinstance(node,ast.ImportFrom) and node.module in modules:
                for i in range(node.lineno-1,node.end_lineno):
                    lines[i]=""
        return ''.join(lines)
    return source

def filter_payload(m):
    assert m['format']==FILTER_FORMAT and m['opening_deployment_enabled'] is False
    return {k:m[k] for k in ('format','event_model','transition_model','future_model','opening_model','likelihood_strength','admission_score_mode','calibration','admission_threshold','opening_deployment_enabled')}

def artifact_payload(model_path,historical):
    m=json.loads(Path(model_path).read_text())
    if historical:
        assert sha(model_path)==OLD_MODEL_SHA and m['format']=='causal-room-count-probability-v1' and m['preferred_learned_family']=='x'
        return {'model':m['models']['x'],'source_model_sha256':sha(model_path),'diagnostic_initial_reference':True}
    if m['format']==FILTER_FORMAT:
        result=filter_payload(m)
    elif m['format']==RELIABILITY_FORMAT:
        result={k:m[k] for k in ('format','reliability_feature_names','reliability_model','reliability_calibration','admission_threshold')}
        result.update(base_filter=filter_payload(m['base_filter']),opening_deployment_enabled=False)
        if 'selected_admission' in m:
            result.update(selected_admission=m['selected_admission'],resource_limits=m['resource_limits'])
    else:
        assert m['format'] in ('v72-variable-support-occupancy-v1','v72-variable-support-temporal-occupancy-v1') and m['feature_width']==485
        keys=('format','feature_width','params','mean','std','calibration','admission_threshold','opening_deployment_enabled')
        if m['format']=='v72-variable-support-temporal-occupancy-v1':keys+=('temporal_state_dim','admission_score_mode')
        result={k:m[k] for k in keys}
    result.update(source_model_sha256=sha(model_path))
    # An opening hazard is trained/diagnostic in V72; no deployment change.
    assert result['opening_deployment_enabled'] is False
    return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--approved-v71-sha',required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--historical-pilot',action='store_true');p.add_argument('--reference-fixture',action='store_true');p.add_argument('--physical-reference-fixture',action='store_true',help='Adapter-only engineering fixture: original trained reference model on exact provisional e119; output cannot be a submission');p.add_argument('--learned-runtime',type=Path);p.add_argument('--learned-runtime-sha256');p.add_argument('--temporal-runtime',type=Path);p.add_argument('--temporal-runtime-sha256');p.add_argument('--filter-runtime',type=Path);p.add_argument('--event-runtime',type=Path);p.add_argument('--reliability-runtime',type=Path);p.add_argument('--final-runtime',type=Path);p.add_argument('--runtime-guard-correction',type=Path);p.add_argument('--approved-runtime-guard-correction-sha');a=p.parse_args()
 assert sha(a.base)==a.approved_v71_sha and a.output.resolve()!=a.base.resolve()
 assert sum((a.historical_pilot,a.reference_fixture,a.physical_reference_fixture))<=1
 if a.historical_pilot or a.reference_fixture:
  assert a.approved_v71_sha==INITIAL_REFERENCE and 'Version 72.ipynb' not in a.output.name
 elif a.physical_reference_fixture:
  assert a.approved_v71_sha==PROVISIONAL_REPAIRED_REFERENCE and 'Version 72.ipynb' not in a.output.name
 else:
  assert a.approved_v71_sha!=INITIAL_REFERENCE, 'Old rollback notebook is not final V71'
 if not a.historical_pilot:
  assert a.learned_runtime and sha(a.learned_runtime)==a.learned_runtime_sha256
  trained=json.loads(a.model.read_text());assert trained['training_reference_notebook_sha256']==(INITIAL_REFERENCE if a.physical_reference_fixture else a.approved_v71_sha)
  assert trained['source_hashes']['occupancy_model_v72.py']==a.learned_runtime_sha256
  assert trained['source_hashes']['occupancy_model.py']==OLD_RUNTIME_SHA and trained['source_hashes']['spec.py']==SPEC_SHA
  if trained['format']=='v72-variable-support-temporal-occupancy-v1':
   assert a.temporal_runtime and a.temporal_runtime_sha256==sha(a.temporal_runtime)==trained['source_hashes']['occupancy_model_v72_temporal.py']
  else:assert a.temporal_runtime is None
  if trained['format'] in (FILTER_FORMAT,RELIABILITY_FORMAT):
   assert a.filter_runtime and a.event_runtime
   assert sha(a.filter_runtime)==trained['source_hashes']['occupancy_model_v72_filter.py']
   assert sha(a.event_runtime)==trained['source_hashes']['event_filter.py']
   if trained['format']==RELIABILITY_FORMAT:
    assert a.reliability_runtime and sha(a.reliability_runtime)==trained['source_hashes']['occupancy_model_v72_reliability.py']
    assert trained['base_filter']['training_reference_notebook_sha256']==(INITIAL_REFERENCE if a.physical_reference_fixture else a.approved_v71_sha)
    if 'selected_admission' in trained:
     assert a.final_runtime
     if a.runtime_guard_correction is not None:
      assert sha(a.runtime_guard_correction)==a.approved_runtime_guard_correction_sha
      guard=json.loads(a.runtime_guard_correction.read_text())
      assert guard['original_runtime_sha256']==trained['source_hashes']['occupancy_model_v72_final.py']
      assert guard['corrected_runtime_sha256']==sha(a.final_runtime)
      assert guard['model_sha256']==sha(a.model) and guard['admission_threshold']==trained['admission_threshold']
      assert guard['original_resource_limits']==trained['resource_limits']
     else:
      assert a.physical_reference_fixture or a.reference_fixture,'Production experimental V72 requires independently reviewed engineering guard correction'
      assert sha(a.final_runtime)==trained['source_hashes']['occupancy_model_v72_final.py']
    else:
     assert a.final_runtime is None and a.runtime_guard_correction is None
     assert a.reference_fixture or a.physical_reference_fixture,'Final reliability must use exact bounded runtime'
   else:assert a.reliability_runtime is None
  else:assert a.filter_runtime is None and a.event_runtime is None and a.reliability_runtime is None and a.final_runtime is None and a.runtime_guard_correction is None
  if not (a.reference_fixture or a.physical_reference_fixture):
   assert trained.get('training_reference_feature_source_sha256')=={'spec.py':SPEC_SHA,'features_physical.py':PHYSICAL_FEATURE_SHA},'Final model must be fitted on exact physical-gateway features'
 assert sha(HERE/'spec.py')==SPEC_SHA and sha(HERE/'features.py')==FEATURE_SHA and sha(HERE/'features_physical.py')==PHYSICAL_FEATURE_SHA and sha(HERE/'historical_count_runtime.py')==OLD_RUNTIME_SHA
 model=artifact_payload(a.model,a.historical_pilot)
 payload=base64.b85encode(gzip.compress(json.dumps(model,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()
 sources=[(HERE/'spec.py').read_text(),strip_source(HERE/'features_physical.py',('from spec import',)),(HERE/'projection.py').read_text()]
 historical=(HERE/'historical_count_runtime.py').read_text()
 if a.historical_pilot:
  sources.extend([historical,strip_source(HERE/'historical_backend.py',('from spec import','from historical_count_runtime import')),'V72Backend=V72HistoricalBackend\n'])
 else:
  # The exact causal transform from predecessor only; no K=3 classifier or
  # native departure heuristics in the final notebook's learned runtime.
  sources.extend([historical[:historical.index('def normalized(p):')],strip_source(a.learned_runtime,('from spec import','from occupancy_model import'))])
  if a.temporal_runtime is not None:sources.append(strip_source(a.temporal_runtime,('from spec import','from occupancy_model_v72 import')))
  if a.filter_runtime is not None:
   event=strip_source(a.event_runtime,('from occupancy_model import',))
   # Embed event features and generic variable-support aggregate DP only;
   # do not restore the historical capped CountEstimator/LearnedEventFilter.
   event=event[:event.index('def count_transition(')]
   sources.extend([event,strip_source(a.filter_runtime,('from spec import','from event_filter import','from occupancy_model_v72 import'))])
   if a.reliability_runtime is not None:
    sources.append(strip_source(a.reliability_runtime,('from event_filter import','from occupancy_model_v72_filter import','from occupancy_model_v72 import')))
   if a.final_runtime is not None:
    sources.append(strip_source(a.final_runtime,('from occupancy_model_v72_filter import','from occupancy_model_v72_reliability import','from occupancy_model_v72 import')))
  sources.extend([strip_source(HERE/'learned_backend.py',('from occupancy_model_v72 import',)),'V72Backend=V72WholeRoomBackend\n'])
 sources.append('import json,gzip,base64\nV72_ARTIFACT=json.loads(gzip.decompress(base64.b85decode('+repr(payload)+')))\n')
 sources.append((HERE/'occupancy_overlay.py').read_text())
 nb=json.loads(a.base.read_text());cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V71StorageSafety' in ''.join(c['source'])]
 if len(cells)!=1:
  # Corrected V71 may rename its storage shell; the exact code-cell call-site
  # checks below, not a filename/previous hash shortcut, identify the actor.
  cells=[c for c in nb['cells'] if c['cell_type']=='code' and LEGACY_BLOCK in ''.join(c['source'])]
 assert len(cells)==1
 cell=cells[0];src=''.join(cell['source']);assert 'V72_ARTIFACT' not in src
 new=modify_upstream(src)+'\n\n'+'\n\n'.join(sources);compile(new,str(a.output),'exec');cell['source']=new.splitlines(keepends=True)
 a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(nb))
 r=dict(base_v71_sha256=sha(a.base),model_sha256=sha(a.model),notebook_sha256=sha(a.output),historical_pilot=a.historical_pilot,reference_fixture=a.reference_fixture,physical_reference_fixture=a.physical_reference_fixture,source_hashes={k:sha(HERE/k) for k in ('spec.py','features_physical.py','historical_count_runtime.py','projection.py','occupancy_overlay.py',('historical_backend.py' if a.historical_pilot else 'learned_backend.py'))},learned_runtime_sha256=sha(a.learned_runtime) if a.learned_runtime else None,temporal_runtime_sha256=sha(a.temporal_runtime) if a.temporal_runtime else None,filter_runtime_sha256=sha(a.filter_runtime) if a.filter_runtime else None,event_runtime_sha256=sha(a.event_runtime) if a.event_runtime else None,reliability_runtime_sha256=sha(a.reliability_runtime) if a.reliability_runtime else None,final_runtime_sha256=sha(a.final_runtime) if a.final_runtime else None,corrected_runtime_receipt_sha256=sha(a.runtime_guard_correction) if a.runtime_guard_correction else None,training_final_runtime_sha256=(trained['source_hashes'].get('occupancy_model_v72_final.py') if not a.historical_pilot else None),scope='Direct room-vacancy prediction replacement; no native intersection, V71 physical storage safety preserved, opening hazard diagnostic, positive actual headcount override; experimental only.')
 print(json.dumps(r,indent=2));a.output.with_suffix('.build.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
