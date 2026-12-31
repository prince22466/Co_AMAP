"""Expanded opening-only pressure search with public action normalization
limits. Keeps normal measured flow cap and all damper/recirc/thermal guards.
Native 1.6 peak remains routine; candidate up to declared legal action bound.
"""
def _r4_pressure_max(a):
 md=a.baseline.building_meta_data.get('action_normalization_metadata',{})
 v=[]
 for name,x in md.items():
  if 'supply_air_static_pressure_setpoint' in name and isinstance(x,dict):
   p=float(x.get('max_native_value',0.))
   if np.isfinite(p)and p>=200.:v.append(p)
 return min(math.sqrt(min(v)/200.),math.sqrt(10.))if v else 1.6

def _r4_quant_pressure(a,air_req,sat,r,low,lower,returning,outside,limits,cap,label,requested_damper=None,requested_pressure=None):
 if not np.isfinite(air_req).all()or np.any(air_req<0):return None
 dmin=limits.min_damper if limits else .10;pmin=limits.min_peak if limits else 1.;rmax=min(.7,limits.max_recirc if limits else .7);pmax=_r4_pressure_max(a)
 if not 0<pmin<=pmax:return None
 sat=295.+10.*float(np.float32((np.clip(sat,285.,305.)-295.)/10.));r=min(rmax,(1.+float(np.float32(2.*np.clip(r,0,rmax)-1.)))*.5)
 p_req=max(pmin,float(np.max(air_req))/a.AIR)
 if requested_pressure is not None:p_req=max(p_req,float(requested_pressure))
 if p_req>pmax:return None
 p32=np.float32(.2*p_req*p_req-1.);p=math.sqrt(max(0.,5.*(1+float(p32))))
 if p<p_req:p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(1+float(p32))))
 d_req=np.maximum(dmin,air_req/(a.AIR*p))
 if requested_damper is not None:d_req=np.maximum(d_req,requested_damper)
 if np.any(d_req>1.+1.e-9):return None
 d32=(2.*np.minimum(1.,d_req)-1.).astype(np.float32);d=(d32.astype(float)+1.)*.5;under=d<d_req;d32[under]=np.nextafter(d32[under],np.float32(np.inf));d=(d32.astype(float)+1.)*.5
 air=a.AIR*p*d;S=min(sat,r*returning+(1-r)*outside)
 if p>pmax+1.e-7 or p32>1. or np.any(d<dmin-1.e-8)or np.any(d>1)or air.sum()>cap or np.any(lower-air*(S-low)>1.e-8):return None
 return sat,r,p,d,air,np.zeros_like(air),label
