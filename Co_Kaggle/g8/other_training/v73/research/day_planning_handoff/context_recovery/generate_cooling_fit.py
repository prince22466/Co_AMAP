from pathlib import Path
p=Path(__file__).parent
s=(p/'timing_fit.py').read_text()
s=s.replace("FIT_ONLY=('tr-count01','tr-count02','tr-count04','tr-count05','tr-count07','tr-count08')","FIT_ONLY=('tr-count05','tr-count06','tr-count07','tr-count08')")
s=s.replace('d8d59518fdb02153263618edf9cae9521696368ef8a2b9d1bf3a682538d8ea85','b94eecb6f8fdc9625f0718e7714cb93ee5b783ea39ff4718cab850158df30a9f')
k=s.index("    site='")
l=s.index('    extension +=',k)
site='        valve = valve0[best_idx]\n'
call="""        if hasattr(self,'_v73_cool_choice'):
            sat = self._v73_cool_choice(sat,recirc,peak,air,valve,outside,current,idle,gain,w_area,real_low,real_high,sl,forecast_risk)
"""
s=s[:k]+f"""    site={site!r}
    M.ensure(base.count(site)==1,'native cooling anchor changed')
    base=base.replace(site,site+{call!r})
"""+s[l:]
s=s.replace('timing_overlay.py','cooling_overlay.py').replace('_V73_TIMING_PLAN','_V73_COOL_PLAN').replace('timing_prereg.json','cooling_prereg.json').replace('timing registration mismatch','cooling registration mismatch')
s=s.replace("('advance','defer')","('small','large')").replace("(-1 if args.variant=='advance' else 1)","(.25 if args.variant=='small' else .50)").replace("('native','discover','advance','defer')","('native','discover','small','large')")
s=s.replace("                step_receipts.append(dict(", """                actual_hvac=env.building.simulator._hvac
                compressor=sum(abs(float(x.air_conditioning_electrical_energy_rate))*300./3_600_000.
                               for x in info.air_handler_reward_infos.values())
                room_oa=[];room_valve=[]
                for name in names:
                    v_ids=actual_hvac.get_vav_ids_for_zone(name)
                    M.ensure(len(v_ids)==1,'unsupported actual VAV mapping')
                    v=actual_hvac.vavs[next(iter(v_ids))]
                    room_oa.append(float(info.zone_reward_infos[name].air_flow_rate)*
                        (1.-float(v.air_handler.recirculation))*float(bool(v.air_handler.run_command)))
                    room_valve.append(float(v.reheat_valve_setting))
                step_receipts.append(dict(compressor_kwh=compressor,room_oa=room_oa,room_valve=room_valve,
                    reward_people=[zones[name][0] for name in names],
                    sat_commands=[float(action['continuous_action'][u['supply']]) for u in native_b.ahus],
                    ahu_first_room=np.cumsum([0]+[len(u['zones']) for u in native_b.ahus]).tolist(),
                    """)
s=s.replace("r['step']>=288 and 'dry_shifts'","288<=r['step']<=820 and 'dry_shifts'")
s=s.replace("    active=[r for r in rows if r['native_active'] and not r['flush']]","    active=[r for r in rows if r.get('native_active') and not r.get('flush')]")
(p/'cooling_fit.py').write_text(s)
