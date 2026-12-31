import os,sys,random,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
root=Path(__file__).resolve().parent.parent;repo=root/'repo';data=repo/'Co_Kaggle/g8/competition_material/Data';os.chdir(data);sys.path[:0]=[str(data),str(repo)];from smart_buildings.evaluate import load_hybrid_environment
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin';random.seed(184271);np.random.seed(184271);env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.;o,_=env.reset();sim=env.building.simulator;s=sim._solver;h=sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp);print('grid',sim.building.temp.shape,'solved',len(s._solved),'mass',sum(s._mass_coupling>0),'B',s._applied.shape,'h',h,'vavs',sim._coupled_vavs,flush=True)
start=time.monotonic();fac=splu(s.matrix(h));print('factor sec',time.monotonic()-start,flush=True);B=s._applied.toarray()*1000;start=time.monotonic();P=fac.solve(B);print('full 30 RHS sec',time.monotonic()-start,'G diag',np.diag(s._sensed@P),flush=True);print('weather',sim.current_timestamp,sim._weather_controller.get_current_temp(sim.current_timestamp),flush=True)
