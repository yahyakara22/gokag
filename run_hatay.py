"""GOKAG pilot senaryosu: yalnızca Hatay. Bölge modeli (istasyonlar, arıza kalibrasyonu) aynen kurulur,
talep ve yerleşim Hatay'ın yaklaşık sınır kutusuyla sınırlanır."""
import json, math, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gokag import aero, coverage, real, gridplan, fleet

HATAY = (35.75, 35.80, 36.75, 36.98)    # lon_min, lat_min, lon_max, lat_max (yaklaşık il sınırı)
HATAY_CITIES = {"Antakya": (36.16, 36.20), "İskenderun": (36.17, 36.59), "Defne": (36.13, 36.18),
                "Kırıkhan": (36.36, 36.50), "Reyhanlı": (36.57, 36.27), "Dörtyol": (36.23, 36.84),
                "Samandağ": (35.97, 36.08), "Altınözü": (36.25, 36.11), "Hassa": (36.52, 36.80),
                "Arsuz": (35.89, 36.41), "Payas": (36.21, 36.76), "İslahiye (Gaziantep)": (36.63, 37.03)}

ap = argparse.ArgumentParser()
ap.add_argument("--uav", type=int, default=10)
ap.add_argument("--alt", type=float, default=300.0)
ap.add_argument("--freq", type=float, default=800.0)
ap.add_argument("--capacity", type=float, default=150.0)
ap.add_argument("--active", type=float, default=0.05)
ap.add_argument("--session_min", type=float, default=3.0)
ap.add_argument("--sites", type=int, default=3400)
ap.add_argument("--launch_km", type=float, default=15.0)
ap.add_argument("--out", default="out_hatay")
a = ap.parse_args()
root = Path(__file__).parent; out = root / a.out; out.mkdir(exist_ok=True)

reg = real.load_worldpop(root / "data/raw/tur_ppp_2020_1km_Aggregated_UNadj.tif")
ocid = sorted((root / "data/raw/opencellid").glob("*.csv*"))
obs = real.sites_from_opencellid(ocid[0]) if ocid else np.empty((0, 2))
sites = np.vstack([obs, real.sites_estimated(reg, a.sites - len(obs))])
up, L = real.fail_sites(sites)
radii = real.site_radius_km(reg, sites)
need_all = real.coverage_mask(reg, sites, radii) & ~real.coverage_mask(reg, sites[up], radii[up])

# Hatay maskesi
ny, nx = reg.pop.shape
lon_c = real.BBOX[0] + (np.arange(nx) + .5) * reg.dx_km / real.KX
lat_c = real.BBOX[1] + (np.arange(ny) + .5) * reg.dy_km / real.KY
H = (lat_c[:, None] >= HATAY[1]) & (lat_c[:, None] <= HATAY[3]) & (lon_c[None, :] >= HATAY[0]) & (lon_c[None, :] <= HATAY[2]) & (reg.pop > 0)
need = need_all & H
people = reg.pop * need; active = people * a.active
sx, sy = sites[:, 0], sites[:, 1]
slon, slat = real.BBOX[0] + sx / real.KX, real.BBOX[1] + sy / real.KY
in_h = (slon >= HATAY[0]) & (slon <= HATAY[2]) & (slat >= HATAY[1]) & (slat <= HATAY[3])

perf = aero.performance(aero.Aircraft(), aero.Payload())
R = coverage.radius_km(a.alt, a.freq, "kentsel")
n_ac, on_st = fleet.aircraft_per_orbit(perf["endurance_reserve_h"], a.launch_km, perf["v_cruise"])

# filo büyüklüğü taraması
big, _ = gridplan.place(active, people, reg.dx_km, reg.dy_km, 40, R, a.capacity)
tot = people.sum(); cum_sig = []; sigm = np.zeros_like(need)
Y, X = np.mgrid[0:ny, 0:nx]
for s in big:
    sigm |= ((X - s["ix"]) * reg.dx_km) ** 2 + ((Y - s["iy"]) * reg.dy_km) ** 2 <= R * R
    cum_sig.append(people[sigm].sum())
cum_sig = np.array(cum_sig); cum_srv = np.cumsum([s["served_users"] for s in big])
def n_for(p):
    k = np.flatnonzero(cum_sig >= p * tot); return int(k[0] + 1) if len(k) else None

stations = big[:a.uav]
sig = np.zeros_like(need)
for s in stations:
    sig |= ((X - s["ix"]) * reg.dx_km) ** 2 + ((Y - s["iy"]) * reg.dy_km) ** 2 <= R * R
    s["lon"] = round(real.BBOX[0] + s["x"] / real.KX, 4); s["lat"] = round(real.BBOX[1] + s["y"] / real.KY, 4)
    s["yakin"] = min(HATAY_CITIES, key=lambda c: math.hypot(*np.subtract(real.to_km(*HATAY_CITIES[c]), (s["x"], s["y"]))))

kpi = dict(
    senaryo="Hatay pilotu (6 Şubat 2023 modeli)",
    hatay=dict(nufus=int(reg.pop[H].sum()), istasyon=int(in_h.sum()), coken=int((~up & in_h).sum()),
               coken_oran_pct=round(100 * (~up & in_h).sum() / max(in_h.sum(), 1), 1),
               hizmetsiz_nufus=int(tot)),
    ucak=dict(rezervli_h=round(perf["endurance_reserve_h"], 2), yorunge_basina_ucak=n_ac, gorevde_kalma_h=round(on_st, 2)),
    kapsama_yaricapi_km=round(R, 2),
    plan=dict(yorunge=len(stations), toplam_ucak=n_ac * len(stations),
              sinyal_altindaki_nufus=int(people[sig].sum()),
              hizmetsiz_nufusun_yuzdesi=round(100 * people[sig].sum() / tot, 1),
              es_zamanli_kullanici=int(sum(s["served_users"] for s in stations)),
              saatte_ulasilabilen_kisi=int(min(people[sig].sum(), sum(s["served_users"] for s in stations) * 60 / a.session_min))),
    hedefler={f"%{p}": (dict(yorunge=n_for(p / 100), ucak=n_for(p / 100) * n_ac) if n_for(p / 100) else "40 yörüngede ulaşılamadı")
              for p in (50, 70, 80, 90)},
    tarama=[dict(yorunge=i + 1, ucak=(i + 1) * n_ac, sinyal_pct=round(100 * cum_sig[i] / tot, 1)) for i in range(len(cum_sig))],
    yorungeler=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()} for s in stations],
)
(out / "plan.json").write_text(json.dumps(kpi, ensure_ascii=False, indent=2), encoding="utf-8")

# --- harita (Hatay'a yakın) ---
x0, y0 = real.to_km(HATAY[0], HATAY[1]); x1, y1 = real.to_km(HATAY[2], HATAY[3])
ext = [0, nx * reg.dx_km, 0, ny * reg.dy_km]
fig, ax = plt.subplots(figsize=(7.5, 9))
im = ax.imshow(np.log10(reg.pop / (reg.dx_km * reg.dy_km) + 1), origin="lower", extent=ext, cmap="Greys", vmax=4)
xc = (np.arange(nx) + .5) * reg.dx_km; yc = (np.arange(ny) + .5) * reg.dy_km
ax.contourf(xc, yc, need.astype(float), levels=[.5, 1.5], colors=["#d62728"], alpha=.35)
for name, pts in real.RUPTURES.items():
    px, py = real.to_km(*zip(*pts)); ax.plot(px, py, "-", c="orange", lw=2.2)
ax.plot([], [], "-", c="orange", lw=2.2, label="fay izi (yaklaşık)")
m = in_h
ax.scatter(sx[m & up], sy[m & up], s=6, c="#2ca02c", label="çalışan istasyon")
ax.scatter(sx[m & ~up], sy[m & ~up], s=8, c="#d62728", marker="x", label="çöken istasyon")
for s in stations:
    ax.add_patch(plt.Circle((s["x"], s["y"]), R, fill=False, ec="#1f77b4", lw=1.8)); ax.plot(s["x"], s["y"], "^", c="#1f77b4", ms=6)
for c, (lo_, la_) in HATAY_CITIES.items():
    x, y = real.to_km(lo_, la_); ax.annotate(c, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.plot([], [], "^", c="#1f77b4", label=f"İHA yörüngesi (R={R:.1f} km)")
ax.fill([], [], c="#d62728", alpha=.35, label="depremle hizmetsiz kalan yerleşim")
ax.set_xlim(x0 - 3, x1 + 3); ax.set_ylim(y0 - 3, y1 + 3); ax.set_aspect("equal")
ax.set_xlabel("doğu (km)"); ax.set_ylabel("kuzey (km)")
ax.set_title(f"GOKAG – Hatay pilotu: {len(stations)} yörünge, {n_ac*len(stations)} uçak\n"
             f"hizmetsiz nüfusun %{kpi['plan']['hizmetsiz_nufusun_yuzdesi']}'i İHA sinyali altında")
ax.legend(loc="lower right", fontsize=7, framealpha=.9)
fig.tight_layout(); fig.savefig(out / "harita.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(np.arange(1, len(cum_sig) + 1), 100 * cum_sig / tot, "-o", ms=3)
ax.set_xlabel("Havadaki yörünge sayısı"); ax.set_ylabel("Sinyal altına alınan hizmetsiz nüfus (%)")
ax2 = ax.secondary_xaxis("top", functions=(lambda n: n * n_ac, lambda u: u / n_ac)); ax2.set_xlabel("Toplam uçak")
ax.grid(alpha=.3); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig(out / "filo_egrisi.png", dpi=150); plt.close(fig)
print(json.dumps({k: v for k, v in kpi.items() if k not in ("yorungeler", "tarama")}, ensure_ascii=False, indent=2))
print("tarama:", [(t["yorunge"], t["sinyal_pct"]) for t in kpi["tarama"][:20]])
