from pathlib import Path
p=Path(__file__).parent
overlay=(p/'cooling_overlay.py').read_text()
overlay=overlay.replace("""        if (not (_V73_DISCOVER or plan is not None) or forecast_risk
                or not self.ctx_now or self.ctx_empty or self.ctx_eod_off
                or getattr(self,'_v73_context_blocked',True)
                or not math.isfinite(self.ctx_people) or self.ctx_people<=0.):
            return sat""","""        for reason,check in [
            ('disabled',not (_V73_DISCOVER or plan is not None)),('forecast_risk',forecast_risk),
            ('no_active_service',not self.ctx_now or self.ctx_empty or self.ctx_eod_off),
            ('storage',getattr(self,'_v73_context_blocked',True)),
            ('nonpositive_or_missing_public_occupancy',not math.isfinite(self.ctx_people) or self.ctx_people<=0.)
        ]:
            if check:
                row['gate']=reason;return sat""")
overlay=overlay.replace("or np.any(valve!=0.):\n            return sat","or np.any(valve!=0.):\n            row['gate']='reheat_or_unsupported_equipment';return sat")
overlay=overlay.replace("or not len(air) or not np.isfinite(air).all() or np.any(air<=0.)):\n            return sat","or not len(air) or not np.isfinite(air).all() or np.any(air<=0.)):\n            row['gate']='invalid_physical_scalars';return sat")
overlay=overlay.replace("            if lowest_mix<=sq:continue","            if lowest_mix<=sq:\n                row['gate']='no_compressor_corner';continue")
overlay=overlay.replace("            if not safe:continue","            if not safe:\n                row['gate']='thermal_corner';continue")
overlay=overlay.replace("            row.setdefault('dry_shifts',[]).append(shift)\n        return sat","            row.setdefault('dry_shifts',[]).append(shift)\n        if row.get('dry_shifts'):row['gate']='eligible'\n        return sat")
assert overlay.count("row['gate']")==6
(p/'cooling_gate_overlay.py').write_text(overlay)
s=(p/'cooling_fit.py').read_text()
s=s.replace('import argparse','import argparse\nfrom collections import Counter')
s=s.replace("with_name('cooling_overlay.py')","with_name('cooling_gate_overlay.py')")
s=s.replace("        prereg_sha256=PREREG,anchor=","        gates=Counter(r.get('gate','not_cooling_hook_or_unclassified') for r in rows if 288<=r['step']<=820),prereg_sha256=PREREG,anchor=")
(p/'inspect_cooling_gate.py').write_text(s)
