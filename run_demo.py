"""GÖKAĞ MVP demo: sentetik deprem senaryosunda İHA filosu görev planı."""
import json, math, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gokag import aero, coverage, scenario, planner, fleet

ap = argparse.ArgumentParser()
ap.add_argument("--uav", type=int, default=12, help="havadaki yörünge sayısı")
ap.add_argument("--alt", type=float, default=300.0, help="uçuş irtifası (m)")
ap.add_argument("--freq", type=float, default=800.0, help="LTE frekansı (MHz)")
ap.add_argument("--capacity", type=float, default=150.0, help="İHA başına eş zamanlı kullanıcı")
ap.add_argument("--active", type=float, default=0.05, help="nüfusun anlık aktif oranı")
ap.add_argument("--base", type=float, nargs=2, default=(55.0, 55.0), help="kalkış üssü (km)")
ap.add_argument("--out", default="out")
a = ap.parse_args()
out = Path(a.out); out.mkdir(exist_ok=True)

perf = aero.performance(aero.Aircraft(), aero.Payload())
R = coverage.radius_km(a.alt, a.freq, "kentsel")
sc = scenario.synthetic()
need = scenario.uncovered_mask(sc)
plan = planner.place_uavs(sc, need, a.uav, R, a.capacity, a.active)

rows, total_ac = [], 0
hops = fleet.backhaul_hops(sc, plan["stations"])
for s, (dbh, nh) in zip(plan["stations"], hops):
    tr = math.hypot(s["x"] - a.base[0], s["y"] - a.base[1])
    n_ac, on_st = fleet.aircraft_per_orbit(perf["endurance_reserve_h"], tr, perf["v_cruise"])
    total_ac += n_ac or 0
    rows.append(dict(**s, transit_km=round(tr, 1), aircraft_needed=n_ac,
                     on_station_h=round(on_st, 2), backhaul_km=round(dbh, 1), backhaul_hops=nh))

n_up, n_all = int(sc.site_up.sum()), len(sc.site_up)
kpi = dict(
    aircraft=dict(endurance_h=round(perf["endurance_h"], 2), endurance_reserve_h=round(perf["endurance_reserve_h"], 2),
                  v_cruise_ms=round(perf["v_cruise"], 1), power_w=round(perf["power_w"]), l_over_d=round(perf["l_over_d"], 1)),
    coverage_radius_km=round(R, 2),
    scenario=dict(population=int(sc.pop.sum()), sites=n_all, sites_failed=n_all - n_up,
                  population_without_service=int(plan["uncovered_population"])),
    plan=dict(orbits=len(rows), aircraft_total=total_ac,
              population_under_uav_signal=int(plan["signal_population"]),
              share_of_unserved_pop_pct=round(100 * plan["signal_population"] / plan["uncovered_population"], 1),
              served_users=int(plan["served_users"]), active_demand=int(plan["total_active_demand"])),
    orbits=rows,
)
(out / "plan.json").write_text(json.dumps(kpi, ensure_ascii=False, indent=2), encoding="utf-8")

# --- harita ---
fig, ax = plt.subplots(figsize=(8, 7.2))
ext = [0, sc.x.max() + sc.cell_km / 2, 0, sc.y.max() + sc.cell_km / 2]
im = ax.imshow(np.log10(sc.pop / sc.cell_km ** 2 + 1), origin="lower", extent=ext, cmap="Greys", alpha=0.85)
ax.contourf(sc.x, sc.y, need.astype(float), levels=[0.5, 1.5], colors=["#d62728"], alpha=0.35)
ax.contour(sc.x, sc.y, need.astype(float), levels=[0.5], colors=["#d62728"], linewidths=0.8)
up = sc.sites[sc.site_up]; dn = sc.sites[~sc.site_up]
ax.scatter(up[:, 0], up[:, 1], s=4, c="#2ca02c", label="çalışan istasyon")
ax.scatter(dn[:, 0], dn[:, 1], s=6, c="#d62728", marker="x", label="çöken istasyon")
for r in rows:
    ax.add_patch(plt.Circle((r["x"], r["y"]), R, fill=False, ec="#1f77b4", lw=1.6))
    ax.plot(r["x"], r["y"], "^", c="#1f77b4", ms=7)
ax.plot(*a.base, "s", c="k", ms=9, label="kalkış üssü")
ax.plot(*sc.epicenter, "*", c="orange", ms=16, mec="k", label="merkez üssü")
ax.plot([], [], "^", c="#1f77b4", label=f"İHA yörüngesi (R={R:.1f} km)")
ax.fill([], [], c="#d62728", alpha=0.35, label="hizmetsiz bölge")
ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
ax.set_title(f"GÖKAĞ görev planı: {len(rows)} yörünge, {total_ac} uçak")
ax.legend(loc="lower right", fontsize=8)
fig.colorbar(im, ax=ax, label="log10 nüfus yoğunluğu (kişi/km²)", shrink=0.8)
fig.tight_layout(); fig.savefig(out / "harita.png", dpi=150); plt.close(fig)

# --- filo büyüklüğü eğrisi ---
Ns = list(range(1, 41))
big = planner.place_uavs(sc, need, Ns[-1], R, a.capacity, a.active)
cum_served = np.cumsum([s["served_users"] for s in big["stations"]])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(range(1, len(cum_served) + 1), cum_served, "-o", ms=3)
ax.set_xlabel("Havadaki İHA (yörünge) sayısı"); ax.set_ylabel("Eş zamanlı hizmet verilen kullanıcı")
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(out / "filo_egrisi.png", dpi=150); plt.close(fig)

print(json.dumps({k: v for k, v in kpi.items() if k != "orbits"}, ensure_ascii=False, indent=2))
