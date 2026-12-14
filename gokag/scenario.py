"""Sentetik afet senaryosu: nüfus ızgarası, baz istasyonları, deprem kaynaklı arızalar.
Gerçek veriyle (WorldPop nüfus, OpenCelliD istasyon) değiştirilebilecek şekilde tasarlandı."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Scenario:
    x: np.ndarray            # hücre merkezleri (km), 1B
    y: np.ndarray
    pop: np.ndarray          # hücre nüfusu (2B, y-x)
    sites: np.ndarray        # (n,2) baz istasyonu konumları (km)
    site_up: np.ndarray      # (n,) çalışıyor mu
    epicenter: tuple
    cell_km: float
    site_radius_km: float

def synthetic(size_km=60.0, cell_km=0.5, seed=7, epicenter=(28.0, 30.0),
              cities=((25, 32, 350e3, 3.0), (42, 20, 180e3, 2.2), (15, 12, 90e3, 1.6)),
              rural_per_km2=40.0, people_per_site=2500.0, site_radius_km=0.8,
              fail_p0=0.95, fail_scale_km=22.0) -> Scenario:
    rng = np.random.default_rng(seed)
    x = np.arange(cell_km / 2, size_km, cell_km)
    y = np.arange(cell_km / 2, size_km, cell_km)
    X, Y = np.meshgrid(x, y)
    dens = np.full_like(X, rural_per_km2)
    for cx, cy, people, sigma in cities:
        g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
        dens += people * g / (2 * np.pi * sigma ** 2)
    pop = dens * cell_km ** 2
    # istasyonlar nüfusla orantılı yerleştirilir (+ kırsal taban)
    n_sites = int(pop.sum() / people_per_site) + int(size_km ** 2 / 40)
    p = (pop + pop.mean() * 0.3).ravel()
    idx = rng.choice(p.size, size=n_sites, replace=True, p=p / p.sum())
    sites = np.c_[X.ravel()[idx], Y.ravel()[idx]] + rng.uniform(-cell_km / 2, cell_km / 2, (n_sites, 2))
    d = np.hypot(sites[:, 0] - epicenter[0], sites[:, 1] - epicenter[1])
    p_fail = fail_p0 * np.exp(-d / fail_scale_km)
    site_up = rng.random(n_sites) > p_fail
    return Scenario(x, y, pop, sites, site_up, epicenter, cell_km, site_radius_km)

def uncovered_mask(sc: Scenario) -> np.ndarray:
    """Çalışan hiçbir yer istasyonunun kapsamadığı hücreler."""
    X, Y = np.meshgrid(sc.x, sc.y)
    covered = np.zeros(X.shape, bool)
    for sx, sy in sc.sites[sc.site_up]:
        r = site_radius(sc, sx, sy)
        covered |= (X - sx) ** 2 + (Y - sy) ** 2 <= r ** 2
    return ~covered

def site_radius(sc: Scenario, sx, sy, urban_density=1000.0, rural_radius_km=5.0):
    """Yer istasyonu kapsama yarıçapı: kentte küçük hücre, kırsalda geniş hücre."""
    i = min(int(sy / sc.cell_km), len(sc.y) - 1); j = min(int(sx / sc.cell_km), len(sc.x) - 1)
    dens = sc.pop[i, j] / sc.cell_km ** 2
    return sc.site_radius_km if dens >= urban_density else rural_radius_km
