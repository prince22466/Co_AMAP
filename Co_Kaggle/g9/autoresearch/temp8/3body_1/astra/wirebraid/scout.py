"""Numerical source screening only, no layouts, no wiring search."""
import csv,json,hashlib,sys
from fractions import Fraction as Q
from pathlib import Path
src,now,out=map(Path,sys.argv[1:4]);low,high,tol=72,180,Q(1,10**6)
ss=[r for r in csv.DictReader(src.open())if low<=int(r['n'])<=high];j=json.loads(now.read_text())
assert len(ss)==high-low+1
rr=sorted(ss,key=lambda r:-Q(r['side_gap']));leads=[dict(n=int(r['n']),archived_gap=r['side_gap']) for r in rr if Q(r['side_gap'])>=tol]
fresh=[r for r in leads if r['n']!=155];assert not fresh
ll=[dict(source=s['name'],range_leads=[k for k in s['lead']if low<=k['n']<=high],all_count_compared=s['compared'])for s in j['sources']];assert all(not s['range_leads'] for s in ll)
out.write_text(json.dumps(dict(range=[low,high],counts=len(ss),material_threshold=str(tol),historical_archive='S9 vs reported leaderboard side; not assumed to be a remaining improvement above S13',historical_only_measurable=leads,archived_largest_other=dict(n=int(rr[1]['n']),gap=rr[1]['side_gap']),known_retired_from_previous_archive_branch=[155],S13_scalar_report_tolerance=j['tolerance'],S13_range_leads=ll,did_read_any_target_poses=False,did_generate_candidate_words=False,no_real_target_selected=True,checksums={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in (src,now)}),indent=2))
