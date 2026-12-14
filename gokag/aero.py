"""Sabit kanatlı elektrikli İHA için havada kalma (endurance) modeli.
Varsayımlar genel küçük İHA literatür değerleridir; gerçek tasarımla güncellenmelidir."""
from dataclasses import dataclass
import math

RHO, G = 1.225, 9.81

@dataclass
class Aircraft:
    span_m: float = 4.0
    aspect_ratio: float = 14.0
    mtow_kg: float = 15.0
    cd0: float = 0.030
    oswald: float = 0.80
    cl_max: float = 1.3
    eta_prop: float = 0.85 * 0.95 * 0.65   # motor * ESC * pervane
    batt_wh_per_kg: float = 230.0
    batt_usable: float = 0.85
    empty_fraction: float = 0.42
    avionics_w: float = 8.0
    reserve: float = 0.25                  # görev sonu rezerv oranı

@dataclass
class Payload:
    name: str = "SDR eNodeB + backhaul telsizi"
    mass_kg: float = 0.99
    power_w: float = 66.0

def performance(ac: Aircraft, pl: Payload) -> dict:
    S = ac.span_m ** 2 / ac.aspect_ratio
    W = ac.mtow_kg * G
    v_stall = math.sqrt(2 * W / (RHO * S * ac.cl_max))
    batt_kg = ac.mtow_kg * (1 - ac.empty_fraction) - pl.mass_kg
    if batt_kg <= 0:
        raise ValueError("Faydalı yük bu uçak için fazla ağır")
    best = None
    v = 1.3 * v_stall
    while v < 35:
        cl = 2 * W / (RHO * v * v * S)
        cd = ac.cd0 + cl ** 2 / (math.pi * ac.oswald * ac.aspect_ratio)
        p = 0.5 * RHO * v ** 3 * S * cd / ac.eta_prop + ac.avionics_w + pl.power_w
        if best is None or p < best[1]:
            best = (v, p, cl / cd)
        v += 0.1
    v, p, ld = best
    e_wh = batt_kg * ac.batt_wh_per_kg * ac.batt_usable
    endurance_h = e_wh / p
    return dict(wing_area_m2=S, v_stall=v_stall, v_cruise=v, power_w=p, l_over_d=ld,
                battery_kg=batt_kg, endurance_h=endurance_h,
                endurance_reserve_h=endurance_h * (1 - ac.reserve))
