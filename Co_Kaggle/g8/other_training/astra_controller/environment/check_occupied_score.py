"""Synthetic occupied two-room scorer sanity check; official reward module."""
import json
from smart_buildings.smart_control.proto import smart_control_reward_pb2 as p
from smart_buildings.smart_control.reward.setpoint_energy_carbon_regret import SetpointEnergyCarbonRegretFunction
from smart_buildings.smart_control.reward.electricity_energy_cost import ElectricityEnergyCost
from smart_buildings.smart_control.reward.natural_gas_energy_cost import NaturalGasEnergyCost
from scoring_record import diagnostic_record

r=SetpointEnergyCarbonRegretFunction(300.,0.,480000.,1230000.,5.,ElectricityEnergyCost(),NaturalGasEnergyCost(),.6,.2,.2)
i=p.RewardInfo();i.start_timestamp.seconds=1700000000;i.end_timestamp.seconds=1700000300
for name,n,t in [("A",4,293),("B",6,295)]:
    z=i.zone_reward_infos[name];z.average_occupancy=n;z.zone_air_temperature=t
    z.heating_setpoint_temperature=294;z.cooling_setpoint_temperature=297
v=r.compute_reward(i);d=diagnostic_record(i,v)
assert abs(v.normalized_productivity_regret+.08)<1e-6
assert abs(v.agent_reward_value+.048)<1e-6
assert d["normalized_unweighted"]["energy"]==d["normalized_unweighted"]["carbon"]==0
print(json.dumps({"scope":"synthetic two-room official scorer only", "expected_D":0.08,
                  "actual_D":-v.normalized_productivity_regret, "expected_weighted_loss":0.048,
                  "actual_weighted_loss":-v.agent_reward_value},indent=2))
