"""GÖKAĞ: 2023 Kahramanmaraş depremleri bölgesinde gerçek nüfus verisiyle görev planı."""
import json, math, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gokag import aero, coverage, real, gridplan, fleet

ap = argparse.ArgumentParser()
ap.add_argument("--uav", type=int, default=25)
ap.add_argument("--alt", type=float, default=300.0)
ap.add_argument("--freq", type=float, default=800.0)
ap.add_argument("--capacity", type=float, default=150.0)
ap.add_argument("--active", type=float, default=0.05)
ap.add_argument("--sites", type=int, default=3400, help="tahmini istasyon sayısı (OpenCelliD yoksa)")
ap.add_argument("--session_min", type=float, default=3.0, help="kişi başı ortalama bağlantı süresi (dk/saat)")
ap.add_argument("--launch_km", type=float, default=15.0, help="mobil kalkış ekibinin yörüngeye uzaklığı")
ap.add_argument("--out", default="out_real")
a = ap.parse_args()
root = Path(__file__).parent; out = root / a.out; out.mkdir(exist_ok=True)

reg = real.load_worldpop(root / "data/raw/tur_ppp_2020_1km_Aggregated_UNadj.tif")
ocid = sorted((root / "data/raw/opencellid").glob("*.csv*")) if (root / "data/raw/opencellid").exists() else []
if ocid:
    obs = real.sites_from_opencellid(ocid[0])
    est = real.sites_estimated(reg, max(a.sites - len(obs), 0))
    sites = np.vstack([obs, est])
    site_src = f"karma: {len(obs)} OpenCelliD konumu ({ocid[0].name}) + {len(est)} nüfusa orantılı tahmin"
else:
    sites = real.sites_estimated(reg, a.sites); site_src = "nüfusa orantılı tahmin"
up, L = real.fail_sites(sites)
radii = real.site_radius_km(reg, sites)
cov_before = real.coverage_mask(reg, sites, radii)
cov = real.coverage_mask(reg, sites[up], radii[up])
need = cov_before & ~cov            # depremle hizmeti kesilen nüfus
people = reg.pop * need
active = people * a.active

perf = aero.performance(aero.Aircraft(), aero.Payload())
R = coverage.radius_km(a.alt, a.freq, "kentsel")
stations, sig = gridplan.place(active, people, reg.dx_km, reg.dy_km, a.uav, R, a.capacity)
n_ac, on_st = fleet.aircraft_per_orbit(perf["endurance_reserve_h"], a.launch_km, perf["v_cruise"])

# kesintisiz hizmet için toplam uçak; her yörünge mobil kalkış ekibinden
lon = lambda x: real.BBOX[0] + x / real.KX
lat = lambda y: real.BBOX[1] + y / real.KY
for s in stations:
    s["lon"], s["lat"] = round(lon(s["x"]), 4), round(lat(s["y"]), 4)
    s["near_city"] = min(real.CITIES, key=lambda c: math.hypot(*(np.subtract(real.to_km(*real.CITIES[c]), (s["x"], s["y"])))))

kpi = dict(
    veri=dict(nufus="WorldPop 2020 1 km (UN düzeltmeli)", istasyon=site_src,
              ariza_modeli=f"p=0,95·exp(-d/{L:.1f} km), d=fay izine uzaklık; hedef oran 1600/3400"),
    ucak=dict(sure_h=round(perf["endurance_h"], 2), rezervli_h=round(perf["endurance_reserve_h"], 2),
              hiz_ms=round(perf["v_cruise"], 1), yorunge_basina_ucak=n_ac, gorevde_kalma_h=round(on_st, 2)),
    kapsama_yaricapi_km=round(R, 2),
    bolge=dict(nufus=int(reg.pop.sum()), istasyon=len(sites), coken=int((~up).sum()),
               coken_oran_pct=round(100 * (~up).mean(), 1), hizmetsiz_nufus=int(people.sum()),
               deprem_oncesi_kapsamasiz=int(reg.pop[~cov_before].sum())),
    plan=dict(yorunge=len(stations), toplam_ucak=n_ac * len(stations),
              iha_sinyali_altindaki_nufus=int(people[sig].sum()),
              hizmetsiz_nufusun_yuzdesi=round(100 * people[sig].sum() / people.sum(), 1),
              es_zamanli_kullanici=int(sum(s["served_users"] for s in stations)),
              aktif_talep=int(active.sum()),
              saatte_ulasilabilen_kisi=int(min(people[sig].sum(),
                  sum(s["served_users"] for s in stations) * 60 / a.session_min)),
              varsayim=f"kişi başı {a.session_min:g} dk/saat bağlantı, nüfusun %{100*a.active:g}'i aynı anda aktif"),
    yorungeler=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()} for s in stations],
)
(out / "plan.json").write_text(json.dumps(kpi, ensure_ascii=False, indent=2), encoding="utf-8")

# --- harita ---
ext = [0, reg.pop.shape[1] * reg.dx_km, 0, reg.pop.shape[0] * reg.dy_km]
fig, ax = plt.subplots(figsize=(11, 7.6))
im = ax.imshow(np.log10(reg.pop / (reg.dx_km * reg.dy_km) + 1), origin="lower", extent=ext, cmap="Greys", vmax=4)
ax.contourf((np.arange(reg.pop.shape[1]) + .5) * reg.dx_km, (np.arange(reg.pop.shape[0]) + .5) * reg.dy_km,
            (need & (reg.pop / (reg.dx_km * reg.dy_km) > 20)).astype(float), levels=[.5, 1.5], colors=["#d62728"], alpha=.35)
for name, pts in real.RUPTURES.items():
    px, py = real.to_km(*zip(*pts)); ax.plot(px, py, "-", c="orange", lw=2.2, label=f"fay izi (yaklaşık): {name}")
ax.scatter(*sites[up].T, s=1.5, c="#2ca02c", label="çalışan istasyon")
ax.scatter(*sites[~up].T, s=2.5, c="#d62728", label="çöken istasyon")
for s in stations:
    ax.add_patch(plt.Circle((s["x"], s["y"]), R, fill=False, ec="#1f77b4", lw=1.4))
for c, (lo_, la_) in real.CITIES.items():
    x, y = real.to_km(lo_, la_); ax.annotate(c, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.plot([], [], "o", mfc="none", mec="#1f77b4", label=f"İHA yörüngesi (R={R:.1f} km)")
ax.fill([], [], c="#d62728", alpha=.35, label="hizmetsiz yerleşim")
ax.set_xlabel("doğu (km)"); ax.set_ylabel("kuzey (km)"); ax.set_aspect("equal")
ax.set_title(f"GÖKAĞ – 6 Şubat 2023 senaryosu: {len(stations)} yörünge, {n_ac*len(stations)} uçak")
ax.legend(loc="upper left", fontsize=7, framealpha=.9)
fig.colorbar(im, ax=ax, label="log10 nüfus yoğunluğu (kişi/km²)", shrink=.7)
fig.tight_layout(); fig.savefig(out / "harita.png", dpi=150); plt.close(fig)

# --- filo eğrisi ---
big, _ = gridplan.place(active, people, reg.dx_km, reg.dy_km, 150, R, a.capacity)
cum = np.cumsum([s["served_users"] for s in big])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(np.arange(1, len(cum) + 1), cum, "-")
ax.set_xlabel("Havadaki yörünge sayısı"); ax.set_ylabel("Eş zamanlı hizmet verilen kullanıcı"); ax.grid(alpha=.3)
ax2 = ax.secondary_xaxis("top", functions=(lambda n: n * n_ac, lambda u: u / n_ac)); ax2.set_xlabel("Toplam uçak")
fig.tight_layout(); fig.savefig(out / "filo_egrisi.png", dpi=150); plt.close(fig)
kpi["filo_egrisi"] = {str(n): int(cum[n - 1]) for n in (10, 25, 50, 100, 150) if n <= len(cum)}
(out / "plan.json").write_text(json.dumps(kpi, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in kpi.items() if k != "yorungeler"}, ensure_ascii=False, indent=2))
