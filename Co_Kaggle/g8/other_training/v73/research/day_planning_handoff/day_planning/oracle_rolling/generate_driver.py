"""Generate rolling-day driver from preserved exact single-day source."""
from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
src=HERE.parent/'oracle_day/pilot.py'
raw=src.read_bytes()
if hashlib.sha256(raw).hexdigest()!='b778471d1e5c409f860aa46035357412c896b2bc22dfa7b97f919ee65b3b7c4e':
    raise ValueError('first pilot source differs')
s=raw.decode()
s=s.replace('6f6e36522be8d9951b644e1cddf28017c272ccfbee41b5fef40c4fda41f1097d','4ed1c9b7de1daf63f4c3104312fd356597201761478caec36ee6ccee5b0a7bf1')
s=s.replace("ARMS=('native','disabled','oracle-mask','oracle-lead60','oracle-lead120')\nN=1152",
            "ARMS=('native','disabled-check','oracle-one-day','oracle-rolling')\nN=1440\nOVERLAY_SHA='16fd3d7ddf84d15922fe1a260c52dd64417681db1f5715886050fbcd67d235bf'")
start=s.index('        end=start+288')
end=s.index('\ndef render(',start)
s=s[:start]+'''        plans=[];summaries=[]
        for j in range(3):
            st=start+288*j;et=st+288
            M.ensure((days[st].astype(int)+3)%7<5 and len(np.flatnonzero(days==days[st]))==288 and
                     (j==0 or days[st]-days[st-288]==np.timedelta64(1,'D')),'need consecutive full weekdays')
            oracle=f['count_now'][st+1:et+1]
            M.ensure(oracle.shape==(288,len(f['room_names'])) and np.isfinite(oracle).all()
                     and np.all(oracle>=0.) and np.all(oracle==np.rint(oracle)),'invalid day occupancy')
            M.ensure(np.array_equal(oracle,f['count_action'][st-1:et-1]),'oracle interval alignment')
            plan=dict(start=st,end=et,day=str(days[st]),room_names=f['room_names'].tolist(),bins=oracle.astype(int).tolist())
            plans.append(plan)
            summaries.append(dict(start=st,end=et,weekday=plan['day'],n_bins=288,room_count=len(plan['room_names']),
                day_plan_sha256=M.sha_bytes(json.dumps(plan,sort_keys=True).encode()),
                capture_sha256=reg['data_sha256'],config_sha256=meta['config_sha256']))
        M.ensure(plans[-1]['end']+288<=N,'need at least full native continuation day')
        reference=dict(actual_now=f['count_now'][:N].copy(),actual_action=f['count_action'][:N].copy(),
                       clocks=clock[:N].copy(),action_hashes=f['action_sha'][:N].copy())
    return meta,plans,reference,summaries
''' + s[end:]
s=s.replace('def render(parent,arm,plan,out):','def render(parent,arm,out):')
s=s.replace("    src+='\\n\\n'+(HERE/'oracle_overlay.py').read_text()","    M.ensure(M.sha(HERE/'oracle_overlay.py')==OVERLAY_SHA,'lead60 overlay changed')\n    src+='\\n\\n'+(HERE/'oracle_overlay.py').read_text()")
s=s.replace("    src+=f'\\n_ORACLE_ARM = {arm!r}\\n_ORACLE_PLAN = {None if arm==\"disabled\" else plan!r}\\n'",
            """    attr='disabled' if arm=='disabled-check' else 'oracle-lead60'
    src+=f'\\n_ORACLE_ARM = {attr!r}\\n_ORACLE_PLAN = None\\n'""")
assert '{None if arm' not in s
s=s.replace("meta,plan,reference,plan_summary=make_plan(args.fit_index,args.case)","meta,plans,reference,plan_summaries=make_plan(args.fit_index,args.case)")
s=s.replace('render(args.parent,args.arm,plan,args.out.with_suffix(', 'render(args.parent,args.arm,args.out.with_suffix(')
s=s.replace("segments={s:M.TrajectoryMetrics() for s in ('pre','day','rebound')}","segments={s:M.TrajectoryMetrics() for s in ('pre','day1','day2','day3','rebound')}")
s=s.replace("    step_receipts=[];buffer=[];prefix=hashlib.sha256();obsh=hashlib.sha256()",
            "    step_receipts=[];room_rows=[];delivery=[];buffer=[];prefix=hashlib.sha256();obsh=hashlib.sha256()")
s=s.replace("    plan_count_checks=0;action_hash_checks=0;", "    plan_count_checks=[0,0,0];action_hash_checks=0;")
s=s.replace("            M.ensure(names==plan['room_names'],'public room order mismatch with plan')",
"""            M.ensure(all(names==p['room_names'] for p in plans),'public room order mismatch with plan')
            scope=None
            if args.arm!='native':
                scope=cls.get_action.__globals__
                M.ensure(scope is policy.actor._oracle_day_targets.__func__.__globals__ and scope['_ORACLE_PLAN'] is None,
                    'oracle actor and policy module bridge mismatch')
            delivered=None""")
s=s.replace("            for t in range(N):\n                clock=", """            for t in range(N):
                # Bridge only the current day's immutable planned counts.
                # Never place the plans list in the policy module.
                day=next((j for j,p in enumerate(plans) if p['start']<=t<p['end']),None)
                wanted=(day if scope is not None and (args.arm in ('oracle-rolling','disabled-check')
                        or (args.arm=='oracle-one-day' and day==0)) else None)
                if wanted!=delivered:
                    import copy
                    scope['_ORACLE_PLAN']=None if wanted is None else copy.deepcopy(plans[wanted])
                    delivery.append(dict(step=t,plan_sha256=None if wanted is None else plan_summaries[wanted]['day_plan_sha256']))
                    delivered=wanted
                if scope is not None:
                    check=scope['_ORACLE_PLAN']
                    M.ensure((wanted is None and check is None) or
                             (wanted is not None and check['start']<=t<check['end'] and
                              M.sha_bytes(json.dumps(check,sort_keys=True).encode())==plan_summaries[wanted]['day_plan_sha256']),
                              'oracle bridge leaked/stale/mutated day plan')
                clock=""")
start=s.index("                if plan['start']-1<=t<plan['end']-1:")
end=s.index("                terms=",start)
s=s[:start]+"""                room_rows.append(np.array([zones[z] for z in names],dtype=float))
                for j,p in enumerate(plans):
                    if p['start']-1<=t<p['end']-1:
                        k=t-p['start']+1
                        M.ensure(np.array_equal(actual,p['bins'][k]),'actual oracle plan bin differs')
                        plan_count_checks[j]+=1
"""+s[end:]
s=s.replace("                seg='pre' if t<plan['start'] else ('day' if t<plan['end'] else 'rebound')",
            """                seg=('pre' if t<plans[0]['start'] else
                     ('day'+str(day+1) if day is not None else 'rebound'))""")
s=s.replace("            M.ensure(plan_count_checks==288,'not all oracle bins verified')",
            "            M.ensure(plan_count_checks==[288,288,288],'not all oracle bins verified')")
s=s.replace("    lens={'pre':plan['start'],'day':288,'rebound':N-plan['end']}",
"""    np.savez_compressed(args.out.with_suffix('.private-npz'),rooms=np.stack(room_rows),room_names=np.asarray(names))
    lens={'pre':plans[0]['start'],'day1':288,'day2':288,'day3':288,'rebound':N-plans[-1]['end']}""")
# Exact replay artifacts do not contain original raw oracle bins.
s=s.replace("prereg_sha256=PROTO,plan=plan_summary,","prereg_sha256=PROTO,plans=plan_summaries,delivery=delivery,")
assert 'plan_summary' not in s
(HERE/'pilot.py').write_text(s)
