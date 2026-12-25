"""Public BaseOccupancy composition for declared simulation-only augmentation.

No new sensor, label, action or reward enters participant policy. Delegates
all count dynamics to official RandomizedArrivalDepartureOccupancy and
LIGHTSWITCHOccupancy classes, with independently seeded room capacities.
"""
from hashlib import sha256
import gin
from smart_buildings.smart_control.models.base_occupancy import BaseOccupancy
from smart_buildings.smart_control.simulator.randomized_arrival_departure_occupancy import RandomizedArrivalDepartureOccupancy
from smart_buildings.smart_control.simulator.stochastic_occupancy import LIGHTSWITCHOccupancy

def room_seed(seed, zone):
    return int.from_bytes(sha256(f"{seed}|{zone}".encode()).digest()[:4],"big")

@gin.configurable
class HeterogeneousPublicOccupancy(BaseOccupancy):
    def __init__(self, zone_assignment, earliest_expected_arrival_hour,
                 latest_expected_arrival_hour, earliest_expected_departure_hour,
                 latest_expected_departure_hour, time_step_sec, seed,
                 time_zone, lunch_zones=(), lunch_start_hour=11, lunch_end_hour=12):
        if not isinstance(zone_assignment,dict) or not zone_assignment:
            raise ValueError("Explicit positive capacity per zone required")
        self.capacities={str(k):int(v) for k,v in zone_assignment.items()}
        if any(v<1 or v>5 for v in self.capacities.values()):
            raise ValueError("Augmentation supports 1–5 inhabitants per zone")
        if not set(lunch_zones)<=set(self.capacities):
            raise ValueError("Unknown lunch zone")
        self.children={}
        self.seed=int(seed)
        self.lunch_zones=tuple(lunch_zones)
        for zone,capacity in self.capacities.items():
            kw=dict(zone_assignment=capacity,earliest_expected_arrival_hour=earliest_expected_arrival_hour,
                    latest_expected_arrival_hour=latest_expected_arrival_hour,
                    earliest_expected_departure_hour=earliest_expected_departure_hour,
                    latest_expected_departure_hour=latest_expected_departure_hour,
                    time_step_sec=time_step_sec,seed=room_seed(seed,zone),time_zone=time_zone)
            if zone in self.lunch_zones:
                self.children[zone]=LIGHTSWITCHOccupancy(**kw,lunch_start_hour=lunch_start_hour,lunch_end_hour=lunch_end_hour)
            else:
                self.children[zone]=RandomizedArrivalDepartureOccupancy(**kw)
    def average_zone_occupancy(self,zone_id,start_time,end_time):
        if zone_id not in self.children:
            raise ValueError(f"Unknown zone {zone_id!r}")
        return self.children[zone_id].average_zone_occupancy(zone_id,start_time,end_time)
