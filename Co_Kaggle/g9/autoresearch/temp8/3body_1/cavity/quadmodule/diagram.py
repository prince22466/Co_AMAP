from pathlib import Path
from fractions import Fraction as F
from html import escape
import json,sys
def main(o):
 z=json.loads((o/'exact.json').read_text());q=[tuple(float(F(v)) for v in x) for x in z['quadrilateral']];out=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="535" viewBox="0 0 1000 535">','<rect width="100%" height="100%" fill="#fcfcfb"/>','<g font-family="system-ui,sans-serif" fill="#16293a"><text x="32" y="39" font-size="25" font-weight="650">One quadrilateral, three exact capacities compared</text><text x="32" y="65" font-size="15">49 is a construction; 47 and 48 are tight upper and lower bounds for the two specified single bearings.</text>']
 for j,(f,t) in enumerate([('upright','Upright only: exactly 47'),('slanted','Tilted only: exactly 48'),('mixed','Both bearings: at least 49')]):
  x0=36+j*321;y0=103;s=31.5
  pts=lambda vs:' '.join(f'{x0+s*x:.3f},{y0+s*(y+.17):.3f}' for x,y in vs)
  out.append(f'<polygon points="{pts(q)}" fill="#eff3f5" stroke="none"/>')
  for row in json.loads((o/(f+'_rational.json')).read_text()):
   x,y,c,v=map(lambda a:float(F(a)),row);pp=[(x+(a*c-b*v)/2,y+(a*v+b*c)/2) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
   out.append(f'<polygon points="{pts(pp)}" fill="{("#5c9eac" if abs(v)>1e-8 else "#f0bf78")}" stroke="#344754" stroke-width=".66"/>')
  out.append(f'<polygon points="{pts(q)}" fill="none" stroke="#1b2c37" stroke-width="1.65"/><text x="{x0}" y="487" font-size="17" font-weight="600">{escape(t)}</text>')
 out.append('<text x="32" y="522" font-size="13">Orange: upright. Blue: tilt with tangent 5/12 (~22.62°). Shaded exterior gaps are inside the same reserved chamber.</text></g></svg>');(o/'module.svg').write_text('\n'.join(out))
if __name__=='__main__':main(Path(sys.argv[1]))
