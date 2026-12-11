"""Finite line capacity note, no solver/real target placements. Reuses only chamber halfspaces and vertices."""
from pathlib import Path
from fractions import Fraction as F
import json,sys
def main(o):
 z=json.loads((o/'exact.json').read_text());S=[tuple(map(F,a)) for a in z['halfplanes']];Q=[tuple(map(F,a)) for a in z['quadrilateral']];lo,hi=Q[0][0],Q[1][0];assert lo==0 and F(6)<hi<F(7)
 # For x between these vertices, top and bottom are the supporting second and fourth chords.
 t,s=S[1],S[3];assert t[1]<0<s[1];m=(t[0]/t[1])-(s[0]/s[1]);b=(s[2]/s[1])-(t[2]/t[1]);assert m>0 and b>F(15,2)
 L=F(55,2);k=27;width=hi-lo;good_phase=width-6;allowed=1-(L-k);assert good_phase+allowed>1
 left=L-b;assert left<20;upper=7*19+20*27;assert upper==673
 out=dict(target_only='n730 illustrative scalar comparison; no placement search or general exclusion',square_width=str(L),fixed_reservation='entire wall-aligned quadrilateral reserved for its 49 tiles; every additional square upright and outside that chamber',core=49,needed_outside=681,lower_chord_band=[str(lo),str(hi)],chord_at_zero=str(b),chord_slope=str(m),fraction_of_x_phases_hitting_seven_lines=str(good_phase),fraction_of_phases_with_exactly_27_box_lines=str(allowed),minimum_phase_intersection_measure=str(good_phase+allowed-1),free_chord_per_seven_line_strictly_less_than='20',upper_upright_complement=upper,upper_total=upper+49,shortfall=730-upper-49)
 (o/'scope.json').write_text(json.dumps(out,indent=2));print(out['upper_total'],out['shortfall'])
if __name__=='__main__':main(Path(sys.argv[1]))
