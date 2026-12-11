from probe import *
from pathlib import Path
o=Path(sys.argv[1]);q=base();svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="468" viewBox="0 0 900 468" role="img"><title>One negative junction prevents a second net tile gain</title><rect width="100%" height="100%" fill="#f7f8f6"/><g font-family="system-ui,sans-serif" fill="#192d38">']
def txt(x,y,s,size=15):svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
def panel(x0,mask,collided):
 s=294/L;yo=387;svg.append(f'<rect x="{x0}" y="{yo-294}" width="294" height="294" fill="white" stroke="#1b4353"/>')
 for i,(x,y,a) in enumerate(q):
  if i not in mask:continue
  c=np.cos(a);t=np.sin(a);vv=[(x0+s*(x+.5*(e*c-f*t)),yo-s*(y+.5*(e*t+f*c)))for e,f in [(-1,-1),(1,-1),(1,1),(-1,1)]];co='#cf805c'if i>=36 else '#a13139' if collided and i in (14,21)else '#bfccd2'
  svg.append('<polygon points="'+' '.join(f'{u:.2f},{v:.2f}' for u,v in vv)+f'" fill="{co}" fill-opacity=".85" stroke="#375767" stroke-width="1"/>')
 if not collided:
  for x in [2.93,3.37,3.81]:svg.append(f'<circle cx="{x0+s*x:.2f}" cy="{yo-s*(L-x):.2f}" r="5" fill="#00777a" stroke="white" stroke-width="1.5"/>')
txt(28,38,'Two diamond openings, one fatal crossing',27);txt(28,72,'Unrepaired 38: one overlapping pair',18);txt(472,72,'Fixed exterior: only three more units can fit',18);panel(46,range(38),True);panel(490,set(range(38))-{14,15,20,21},False);txt(28,418,'Orange diamonds are legal; red uprights overlap.',14);txt(472,418,'Every unblocked unit contains a teal marker.',14);txt(28,447,'Box side 6.74. The upper bound applies to the pictured fixed exterior, not to all 38-square packings.',14)
(o/'junction.svg').write_text(''.join(svg+['</g></svg>']))
