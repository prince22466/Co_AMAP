"""Insert bounded inverse dry-cooling candidates into V78's existing scorer."""

import argparse
import json
from pathlib import Path

_FLAG_ANCHOR = "V74_SERVICE_ENABLED = True\n"
_BANK_ANCHOR = "        if len(rows)==1:\n            self._v73_note('v74_no_alternative');return None\n"

HELPER = '''

V80_EQUIV_ENABLED = True

def _v80_inverse_dry_rows(ref, idle, gain, demand, returning, outside, *,
                          air_scale, min_peak, min_damper, max_recirc,
                          max_air, sat_grid):
    """Generate at most two quantized colder-SAT candidates at equal nominal service.

    Preserve T*=(idle+gain*a*S)/(1+gain*a) at each room by solving
    C=(idle-T*)/gain, a_new=C/(T*-S_new), with no water/reheat.
    These are hypotheses; V78's unchanged robust scorer decides.
    """
    sat0, rc0, pk0, dm0, ar0, vl0, _ = ref
    idle,gain,demand,ar0,vl0 = [np.asarray(v,dtype=float) for v in
                               (idle,gain,demand,ar0,vl0)]
    if (idle.ndim!=1 or not idle.size or any(v.shape!=idle.shape or
            not np.isfinite(v).all() for v in (idle,gain,demand,ar0,vl0))
            or not all(map(math.isfinite,(sat0,rc0,pk0,returning,outside,
                    air_scale,min_peak,min_damper,max_recirc,max_air)))
            or air_scale<=0. or not 0.<min_peak<=1.60
            or not 0.<=min_damper<=1. or not 0.<=rc0<=max_recirc
            or max_air<=0. or np.any(gain<=0.)
            or np.any(vl0!=0.) or np.any(demand>0.)
            or not np.any(demand<0.) or np.any(ar0<=0.)):
        return []
    # Match the native scorer's recirculation convention. Command recirc is
    # already quantized by the incoming native action; verify its roundtrip.
    rc_cmd=np.float32(2.*rc0-1.)
    rc_dec=(float(rc_cmd)+1.)*.5
    # The telemetry command encoding has a represented ceiling (.7 may
    # decode a few ulps above .7); reject material differences, and verify
    # modeled service with the roundtrip rather than clipping airflow.
    if abs(rc_dec-rc0)>1e-7 or rc_dec>max_recirc+1e-7:
        return []
    mixed = rc0*returning + (1.-rc0)*outside
    mixed_cmd = rc_dec*returning + (1.-rc_dec)*outside
    supply0=min(sat0,mixed)
    ref_temp=(idle+gain*ar0*supply0)/(1.+gain*ar0)
    # Use the stable equivalent power identity, avoiding cancellation
    # when idle and T* differ by only a few floating-point ulps.
    cooling=ar0*(ref_temp-supply0)
    if np.any(~np.isfinite(cooling)) or np.any(cooling<=0.):
        return []
    grid={285.0,*[float(s) for s in sat_grid if math.isfinite(float(s))
                  and 285.<=float(s)<=305.]}
    lower=[s for s in grid if s < supply0-1e-6]
    if not lower:
        return []
    targets=sorted({min(lower),max(lower)},reverse=True)
    rows=[]
    for target in targets:
        sat_cmd=np.float32((target-295.)/10.)
        sat=295.+10.*float(sat_cmd)
        supply=min(sat,mixed)
        supply_cmd=min(sat,mixed_cmd)
        if supply>=supply0-1e-6 or not 285.<=sat<=305.:
            continue
        gap=ref_temp-supply
        if np.any(gap<=0.):
            continue
        req=cooling/gap
        p_req=max(min_peak,float(np.max(req))/air_scale)
        if not math.isfinite(p_req) or p_req>min(1.60,pk0)+1e-9:
            continue
        p32=np.float32(.2*p_req*p_req-1.)
        p=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if p<p_req:
            p32=np.nextafter(p32,np.float32(np.inf))
            p=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if not min_peak<=p<=1.60+1e-7 or p>pk0+1e-7:
            continue
        damper_req=req/(air_scale*p)
        if np.any(damper_req<min_damper-1e-12) or np.any(damper_req>1.+1e-12):
            continue  # Minimum flow prevents equivalence; never force clipping.
        d32=(2.*damper_req-1.).astype(np.float32)
        d=(d32.astype(float)+1.)*.5
        # Round upwards only for float32 boundary representation of the
        # equipment floor. Reject if this breaks thermal equivalence.
        below=d<min_damper
        if np.any(below):
            d32[below]=np.nextafter(d32[below],np.float32(np.inf))
            d=(d32.astype(float)+1.)*.5
        ar=air_scale*p*d
        if (np.any(d<min_damper) or np.any(d>1.)
                or not np.isfinite(ar).all() or ar.sum()>max_air
                or np.any(ar>ar0+1e-7) or not ar.sum()<ar0.sum()-1e-7):
            continue
        # Check both the modeled row and actual float32 command reconstruction.
        for s in (supply,supply_cmd):
            predicted=(idle+gain*ar*s)/(1.+gain*ar)
            if np.max(np.abs(predicted-ref_temp))>2e-6:
                break
        else:
            rows.append((sat,rc0,p,d,ar,np.zeros_like(vl0),
                         'equiv_cold_sat_less_air'))
    return rows
'''

BANK = '''        # V80: bounded inverse dry-cooling family; native guards and scoring unchanged.
        if globals().get('V80_EQUIV_ENABLED', False) is True and np.all(vl0==0.):
            # Reject non-dry native intercepts (e.g. any hidden water service),
            # unsupported capacity, or emergency/mixed demand. The containing
            # secondary optimizer has already checked native emergency flags.
            if np.allclose(native[1],ar0*supply0,rtol=2e-6,atol=2e-6):
                maxcap=self.MAX_FLOW_M3_S
                if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
                    maxcap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
                max_recirc=min(.70, limits.max_recirc if limits is not None else .70)
                for row in _v80_inverse_dry_rows(
                        ref,idle,gain,demand,returning,outside,air_scale=self.AIR,
                        min_peak=min_peak,min_damper=min_damper,max_recirc=max_recirc,
                        max_air=float(maxcap)*self.AIR_RHO_CP,sat_grid=self.SAT_CANDIDATES):
                    if any(_v75_candidate_equal(row, old) for old in rows):
                        continue
                    rows.append(row)
                    self._v73_note('v80_equiv_cold_proposals')
'''

def patch_source(source):
    """One exact insertion per anchor; compose with other V80 patches."""
    if source.count(_FLAG_ANCHOR)!=1 or source.count(_BANK_ANCHOR)!=1:
        raise ValueError("Unexpected V78 source layout")
    if "_v80_inverse_dry_rows" in source:
        raise ValueError("Inverse patch already present")
    return source.replace(_FLAG_ANCHOR,_FLAG_ANCHOR+HELPER,1).replace(
        _BANK_ANCHOR,BANK+_BANK_ANCHOR,1)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.input.suffix==".ipynb":
        nb=json.loads(args.input.read_text())
        hits=[cell for cell in nb["cells"] if cell["cell_type"]=="code" and
              "class TransferPolicy(" in "".join(cell["source"])]
        if len(hits)!=1:
            raise ValueError("Expected exactly one controller cell")
        hits[0]["source"]=patch_source("".join(hits[0]["source"])).splitlines(keepends=True)
        args.output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n")
    else:
        args.output.write_text(patch_source(args.input.read_text()))

if __name__=="__main__":
    main()
