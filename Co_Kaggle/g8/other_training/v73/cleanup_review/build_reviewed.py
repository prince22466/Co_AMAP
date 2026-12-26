"""Reproduce the canonical V73 dead-code cleanup + fail-closed plant-map fix."""
import argparse,hashlib,json
from pathlib import Path
from clean_notebook import clean_notebook,sha
OLD='        plant=set(b.supply_indices+b.pressure_indices+b.recirc_indices+b.water_indices)\n'
NEW="""        # Check the raw positional plant arrays: the native constructor casts
        # to int, and a set alone would conceal aliased plant commands.  The
        # optional planner must abstain instead of targeting an ambiguous map.
        plant_indices=[]
        for field,parsed in (('temp_indices',b.supply_indices),
                             ('pressure_indices',b.pressure_indices),
                             ('recirculation_indices',b.recirc_indices),
                             ('water_indices',b.water_indices)):
            raw=list(meta[field])
            if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer))
                   or not 0<=i<b.n_continuous for i in raw):return False
            if raw!=parsed:return False
            plant_indices.extend(raw)
        plant=set(plant_indices)
        if len(plant)!=len(plant_indices):return False
"""
def build(original):
    cleaned,report=clean_notebook(original, strict=True)
    nb=json.loads(cleaned);source=''.join(nb['cells'][1]['source'])
    assert source.count(OLD)==1
    updated=source.replace(OLD,NEW)
    compile(updated,'cleaned V73','exec')
    nb['cells'][1]['source']=updated.splitlines(keepends=True)
    out=json.dumps(nb).encode()
    report.update(cleaned_sha256=sha(cleaned),reviewed_sha256=sha(out),reviewed_lines=len(updated.splitlines()),
        bugfix='V73 plant map must reject aliased, non-integral/boolean/string and out-of-range raw plant indices; optional planner fails closed, native unaffected')
    return out,report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    o,r=build(a.source.read_bytes());a.destination.write_bytes(o);a.report.write_text(json.dumps(r,indent=2)+'\n')
