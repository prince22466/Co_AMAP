"""Closed-form scope, no n282 coordinates or whole-box search."""
from fractions import Fraction as F
import math,json
L=F('16.980');W=F('16.990');T=F(73);U=F(275,4)
def run(x):
 assert T**2>17*x*x>U*U  # 17 along a slipped column impossible; 16-repetition span can fit.
 assert 70**2<17*x*x # one 17-square turn with zero vertical offset fits horizontally.
 h=float(x)/17.;c=4/math.sqrt(17);s=1/math.sqrt(17);discount=1-(c+s-h)/(c*s);nreq=float(282-16*x)
 return dict(side=str(x),target_waste=str(x*x-282),unchanged_horizontal_cap=17*16,required_column_span_to_fit_17='73/sqrt(17)',unchanged_wall_period_area='1/8',strictly_unaffordable_naive_wall_periods=int((x*x-282)*8)+1,
 two_15_period_twin_seams_trapped_area='225/64',remaining_after_two_15_period_seams=str(x*x-282-F(225,64)),scoped_zero_to_14deg_tilt_count=math.ceil(nreq/discount),angle_discount=discount)
if __name__=='__main__':print(json.dumps([run(L),run(W)],sort_keys=True,indent=2))
