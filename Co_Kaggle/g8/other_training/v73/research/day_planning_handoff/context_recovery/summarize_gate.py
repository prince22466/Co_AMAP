"""Generate read-only diagnostic overlays preserving exact timing policy logic."""
from pathlib import Path
p=Path(__file__).parent
overlay=(p/'timing_overlay.py').read_text()
overlay=overlay.replace("        if (row['storage_blocked'] or row['flush'] or not self.ctx_soon or self.ctx_now\n                or self.ctx_people != 0. or self.holiday_mode or len(current)==0):\n            return native", """        for reason, check in (
                ('storage',row['storage_blocked']),('flush',row['flush']),
                ('not_soon_or_already_now',not self.ctx_soon or self.ctx_now),
                ('occupied_or_unknown',self.ctx_people!=0.),('holiday',self.holiday_mode),
                ('empty_ahu',len(current)==0)):
            if check:
                row['gate']=reason
                return native""")
overlay=overlay.replace("np.any(gain<=0.) or np.any(sig<0.)):\n            return native","np.any(gain<=0.) or np.any(sig<0.)):\n            row['gate']='invalid_model';return native")
overlay=overlay.replace("        if any(risks) or bool(np.any(idle<lo-2.0)):\n            return native", """        if any(risks) or bool(np.any(idle<lo-2.0)):
            row['gate']='current_emergency' if risks[0] else 'idle_forecast_emergency'
            return native""")
overlay=overlay.replace("            row.setdefault('dry_shifts',[]).append(shift)\n        return native","            row.setdefault('dry_shifts',[]).append(shift)\n        row['gate']='dry_eligible' if row.get('dry_shifts') else 'same_or_unsupported_dry_glide'\n        return native")
assert overlay.count("row['gate']")==4
(p/'gate_timing_overlay.py').write_text(overlay)
e=(p/'timing_fit.py').read_text().replace('import argparse','import argparse\nfrom collections import Counter')
e=e.replace("with_name('timing_overlay.py')","with_name('gate_timing_overlay.py')")
e=e.replace("        prereg_sha256=PREREG,anchor=","        gates=Counter(('native_active_' if r['native_active'] else 'native_inactive_')+r.get('gate','no_gate') for r in rows if r['step']>=288),prereg_sha256=PREREG,anchor=")
(p/'inspect_gate_fit.py').write_text(e)
