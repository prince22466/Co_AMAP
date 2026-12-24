"""Lossless archive of exact numeric inputs/targets used by the C6 factual estimator."""
import argparse
import json
from pathlib import Path
import numpy as np
from schema import (GLOBAL_NAMES, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES, CANDIDATE_NAMES)
from dense_value import (FOCAL_ACTION,HEADS,digest,read_facts)
HERE=Path(__file__).resolve().parent
ARRAYFILE='factual_features_float64.npz'
INFOFILE='factual_features_manifest.json'

def feature_names():
    def pool(prefix,names):
        return [f'{prefix}.{agg}.{n}' for agg in ('mean','std','min','max') for n in names]
    return (['global.'+k for k in GLOBAL_NAMES]+pool('building_zones',BUILDING_ZONE_NAMES)
            +pool('focal_pre_action',FOCAL_ZONE_NAMES[:FOCAL_ACTION])
            +['candidate.'+k for k in CANDIDATE_NAMES]+pool('focal_action',FOCAL_ZONE_NAMES[FOCAL_ACTION:]))

def pack(rows,x,y,src,dest):
    if (dest/ARRAYFILE).exists() or (dest/INFOFILE).exists():raise ValueError('existing packed output')
    if x.dtype!=np.float64 or y.dtype!=np.float64:raise ValueError('archive requires original float64 arrays')
    if x.shape!=(len(rows),len(feature_names())) or y.shape!=(len(rows),4,3):raise ValueError('invalid model array shapes')
    dest.mkdir(parents=True,exist_ok=True)
    metadata=np.array([json.dumps(a,separators=(',',':'),ensure_ascii=True,allow_nan=False) for a in rows])
    np.savez_compressed(dest/ARRAYFILE,X=x,Y=y,row_provenance_json=metadata)
    info={'version':'v68-c6-feature-archive-v1','canonical_factual_sha256':digest(src),
          'canonical_factual_bytes':src.stat().st_size,'archive_sha256':digest(dest/ARRAYFILE),'schema_sha256':digest(HERE/'schema.json'),
          'count':len(rows),'split':rows[0]['split'],'dtype':'float64','feature_names':feature_names(),
          'target_heads':list(HEADS),'target_components':['weighted_energy_cost','weighted_carbon','weighted_discomfort'],
          'notes':'Exact pooled model matrix, raw measured targets with NaNs for unavailable horizons, and ordered row provenance. Shared tick outcomes retained across AHUs. Not a reversible serialization of unpooled room arrays.'}
    (dest/INFOFILE).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    rr,xx,yy,_=load(dest,rows[0]['split'])
    if rr!=rows or xx.tobytes()!=np.ascontiguousarray(x).tobytes() or yy.tobytes()!=np.ascontiguousarray(y).tobytes():
        raise ValueError('lossless archive round trip failed')
    return info

def load(d,split):
    info=json.loads((d/INFOFILE).read_text())
    if (info['version']!='v68-c6-feature-archive-v1' or info['split']!=split or
        info['schema_sha256']!=digest(HERE/'schema.json') or info['archive_sha256']!=digest(d/ARRAYFILE) or
        info['feature_names']!=feature_names() or info['target_heads']!=list(HEADS)):
        raise ValueError('pooled archive shape/schema/digest mismatch')
    with np.load(d/ARRAYFILE,allow_pickle=False) as a:
        x=a['X'];y=a['Y'];rows=[json.loads(i) for i in a['row_provenance_json']]
    if len(rows)!=info['count'] or x.shape!=(len(rows),len(feature_names())) or y.shape!=(len(rows),4,3):
        raise ValueError('archive length mismatch')
    if x.dtype!=np.float64 or y.dtype!=np.float64 or not np.isfinite(x).all() or np.isinf(y).any():
        raise ValueError('bad archived numeric inputs')
    if any(r['split']!=split or r['role']!='native' for r in rows) or len({r['state_id'] for r in rows})!=len(rows):
        raise ValueError('bad archived factual identity/role/split')
    return rows,x,y,info

def source_signature(d):
    if (d/'factual.jsonl').is_file():return digest(d/'factual.jsonl')
    return json.loads((d/INFOFILE).read_text())['canonical_factual_sha256']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--split',choices=['train','holdout'],required=True)
    a=p.parse_args();src=a.panel/'factual.jsonl';rr,x,y=read_facts(src,a.split);print(pack(rr,x,y,src,a.out)['archive_sha256'])
