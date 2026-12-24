"""Campaign3: same proven common-state collector, now with ragged native per-zone context."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign2"))
import collect_campaign as campaign
from collect_panel import feature_record as scalar_features
from replay_original import save_instrumented_scores as original_score_loader
import collect


STATE_FIELDS={
    "current_K":"current","idle_K":"idle","gain":"gain","memory":"mem","sigma":"sig",
    "target_low_K":"low","target_high_K":"high","comfort_low_K":"real_low","comfort_high_K":"real_high",
    "rollout_low_K":"roll_low","rollout_high_K":"roll_high","vacant_inferred":"vacant",
    "area_weight":"w_area","demand":"demand","lower_demand":"lower","safe_margin_K":"safe_margin",
}
ACTION_FIELDS={"air":"air0","valve":"valve0","damper":"dampers"}
CORNER_FIELDS=("next_K","free_next_K","net_heat_kw","reheat_kw","supply_K")


def rich_zone_features(d,inc,alt):
    row=scalar_features(d,inc,alt)
    n=len(d["current"])
    collect.check(n>0,"empty AHU room vector")
    zones={}
    def room_array(value):
        arr=np.broadcast_to(np.asarray(value,dtype=float),(n,))
        collect.check(np.isfinite(arr).all(),"nonfinite native room feature")
        return arr.tolist()
    for name,key in STATE_FIELDS.items():
        zones[name]=room_array(d[key])
    forecast=d["self"]._observed_zone_forecast
    shape=(len(d["run0"]),2,n)
    for key in CORNER_FIELDS:
        collect.check(forecast[key].shape==shape,"wrong candidate/corner/room shape")
    for suffix,j in (("inc",inc),("alt",alt)):
        for name,key in ACTION_FIELDS.items():
            zones[f"{name}_{suffix}"]=room_array(d[key][j])
        for key in CORNER_FIELDS:
            for c in range(2):
                zones[f"{key}_{suffix}_c{c}"]=room_array(forecast[key][j,c])
    row.update(zone_count=n,zone_mask=[1]*n,zone_features=zones)
    return row


def save_zone_scores(nb,work,load_controller):
    # The original-score loader has already inserted its passive cost hook.
    # This additional observation is copied after the native first advance.
    def zone_load(version,*,path):
        if path!=nb:
            doc=json.loads(path.read_text(encoding="utf-8"))
            cells=[c for c in doc["cells"] if c.get("cell_type")=="code" and
                   "class TransferPolicy(" in "".join(c["source"])]
            collect.check(len(cells)==1,"unexpected policy notebook layout")
            src="".join(cells[0]["source"])
            anchor="            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)\n"
            collect.check(src.count(anchor)==1,"ambiguous first-step forecast anchor")
            src=src.replace(anchor,anchor+
                """            if h == 0:
                self._observed_zone_forecast = {
                    "next_K": x_next.copy().reshape(n_cand, 2, n_z),
                    "free_next_K": free_next.copy().reshape(n_cand, 2, n_z),
                    "net_heat_kw": (intercept - air_s * x_next).reshape(n_cand, 2, n_z).copy(),
                    "reheat_kw": (intercept - air_s * supply_col).reshape(n_cand, 2, n_z).copy(),
                    "supply_K": np.broadcast_to(supply_col, (n_rows, n_z)).reshape(n_cand, 2, n_z).copy(),
                }
""")
            cells[0]["source"]=src.splitlines(keepends=True)
            path.write_text(json.dumps(doc),encoding="utf-8")
        return load_controller(version,path=path)
    return original_score_loader(nb,work,zone_load)


def main():
    # Reuse the earlier validated process/fork/attempt logic unchanged.
    # Replace only the passive feature extraction and notebook observation loader.
    campaign.feature_record=rich_zone_features
    campaign.save_instrumented_scores=save_zone_scores
    if "--manifest" not in sys.argv and not any(x.startswith("--manifest=") for x in sys.argv):
        sys.argv+=["--manifest",str(HERE/"manifest.tsv")]
    campaign.main()


if __name__=="__main__":
    main()
