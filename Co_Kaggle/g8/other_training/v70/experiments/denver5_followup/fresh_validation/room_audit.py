"""Independently verify per-room full/opening statistics and the occupancy-path digest."""
import csv
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path


def check(ok,message):
    if not ok: raise ValueError(message)


def audit_room(receipt):
    r=json.loads(receipt.read_text())
    root=receipt.parent; ids=sorted(r['by_room'])
    check(bool(ids),'empty zone set')
    count=0; accrued={p:{z:[0,0,0,0.,0.] for z in ids} for p in ('all','opening_hour')}
    peaks={p:{z:[None,None] for z in ids} for p in accrued}
    occ=hashlib.sha256(); digest=hashlib.sha256(); service=hashlib.sha256()
    with gzip.open(root/'room_trace.csv.gz','rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):digest.update(chunk)
    with gzip.open(root/'trace.csv.gz','rt') as tf,gzip.open(root/'room_trace.csv.gz','rt') as rf:
        source=iter(csv.DictReader(rf))
        for t in csv.DictReader(tf):
            step=int(t['step']);check(step==count,'misaligned main trace');stamp=t['utc_end'];oh=int(t['opening_hour'])
            occ.update(stamp.encode()+b'\0'); room_counts=[0,0,0,0.,0.]
            for z in ids:
                e=next(source)
                check((e['room'],int(e['step']),e['utc_end'],int(e['opening_hour']))==(z,step,stamp,oh),'room record alignment')
                n,v,lo,hi=(float(e[k]) for k in ('occupants','temp_K','heating_K','cooling_K'))
                check(n>=0 and lo<=hi and all(map(math.isfinite,(n,v,lo,hi))),'malformed room data')
                occ.update(z.encode()+b'\0'+struct.pack('!d',n))
                svc=tuple(float(e[k]) for k in ('delivered_airflow_m3_s','delivered_outdoor_m3_s','delivered_reheat_W','delivered_airside_W'))
                check(all(map(math.isfinite,svc)) and 0<=svc[1]<=svc[0],'invalid native service values')
                service.update(z.encode()+b'\0'+struct.pack('!dddd',*svc))
                if n<=0:continue
                c,h=max(0.,lo-v),max(0.,v-hi)
                room_counts[0]+=1;room_counts[1]+=c>0;room_counts[2]+=h>0
                room_counts[3]=max(room_counts[3],c);room_counts[4]=max(room_counts[4],h)
                for p in (('all','opening_hour') if oh else ('all',)):
                    st=accrued[p][z];st[0]+=1;st[1]+=c>0;st[2]+=h>0
                    if c>st[3]:st[3]=c;peaks[p][z][0]={'step':step,'reward_timestamp':stamp}
                    if h>st[4]:st[4]=h;peaks[p][z][1]={'step':step,'reward_timestamp':stamp}
            vals=[float(t[k]) for k in ('occupied_rooms','cold','hot','worst_cold_K','worst_hot_K')]
            check(vals==room_counts,'per-tick room totals mismatch');count+=1
        check(next(source,None) is None,'extra room records')
    check(count==r['steps'],'wrong number of room trace steps')
    check(accrued['all']==r['by_room'] and accrued['opening_hour']==r['by_room_opening_hour'],'room receipt mismatch')
    check(peaks==r['per_room_peak_first_timestamp'],'peak timestamp mismatch')
    check(occ.hexdigest()==r['occupancy_and_time_sha256'],'occupancy digest mismatch')
    check(service.hexdigest()==r['delivered_service_sha256'],'service digest mismatch')
    return {'actual_service_digest_verified':True,'rooms':len(ids),'room_trace_rows':len(ids)*count,'uncompressed_room_trace_sha256':digest.hexdigest(),'all_room_peaks_verified':True,'occupancy_and_time_digest_verified':True}
