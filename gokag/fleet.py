"""Dönüşümlü filo: bir yörüngeyi kesintisiz tutmak için gereken uçak sayısı ve backhaul zinciri."""
import math
import numpy as np

def aircraft_per_orbit(endurance_h, transit_km, v_ms, turnaround_h=0.5):
    transit_h = transit_km * 1000 / v_ms / 3600
    on_station = endurance_h - 2 * transit_h
    if on_station <= 0:
        return None, on_station
    cycle = endurance_h + turnaround_h               # kalkış -> iniş -> batarya değişimi
    return math.ceil(cycle / on_station), on_station

def backhaul_hops(sc, stations, hop_km=30.0):
    """Her İHA'dan en yakın çalışan yer istasyonuna gereken telsiz atlaması sayısı."""
    up = sc.sites[sc.site_up]
    out = []
    for s in stations:
        d = np.hypot(up[:, 0] - s["x"], up[:, 1] - s["y"]).min() if len(up) else math.inf
        out.append((float(d), max(1, math.ceil(d / hop_km))))
    return out
