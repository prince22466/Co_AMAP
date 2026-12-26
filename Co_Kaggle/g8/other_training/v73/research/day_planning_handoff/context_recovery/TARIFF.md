# Competition electricity vs gas tariffs

Organizer paths below are relative to
`Co_Kaggle/g8/competition_material/Data/smart_buildings/smart_control`
in Co_AMAP `b62304907c220ad08fc5f12b83c38f3a8cdb65ce`, also used by the
known FIT evaluator. The 30 shipped training scenarios all instantiate
the default electricity and gas cost models. No hidden-case metadata read.

- `reward/electricity_energy_cost.py`: Workdays (Mon–Fri excluding US
  holidays) are 16¢/kWh 00:00–05:59, 18¢/kWh 06:00–11:59, 20¢/kWh
  12:00–18:59, then 16¢/kWh 19:00–23:59. Other days are flat at
  16¢/kWh. Grid carbon uses one shared hourly schedule every day:
  0.102591917 kg/kWh noon, 0.093578957 at 18:00, 0.092463550 at 19:00,
  0.091729147 at 20:00. So 18:00 is lower carbon but the same raw price
  as noon on workdays; 19:00 is lower raw price and carbon.
- `reward/natural_gas_energy_cost.py` and `utils/constants.py`: Gas price
  varies by billing month, not hour. The actual code converts its inputs
  to ~3.08¢/kWh in January, ~2.28¢/kWh in May. Gas carbon is fixed at
  0.181253 kg/kWh. These are simulator assumptions, not local utilities.
- `utils/conversion_utils.py`: Start hour/date come from interval-start UTC
  protobuf timestamps, not the user's location. The same hour convention
  is used for both electricity and normalization references.
- `reward/setpoint_energy_carbon_regret.py`: The electricity and natural
  gas dollar amounts are summed and divided by modeled maximum electric
  plus gas costs **at the same instant**; carbon has its own analog. For a
  January workday with 80 kW electric/205 kW gas reference, 1 kWh of
  electricity measured over five minutes incurs weighted energy cost .021516
  and carbon .005428 at noon vs .020095 and .004981 at 19:00 (both weights
  .2), all else equal and no gas energy used in the example. Not a real
  dollar bill nor a direct promise that scheduling later lowers whole-episode
  score; check thermal retention, rebound, and occupancy.
