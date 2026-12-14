"""Gerçek veri senaryosu: 6 Şubat 2023 Kahramanmaraş depremleri bölgesi.
Nüfus: WorldPop 2020, 1 km (UN düzeltmeli), CC BY 4.0.
Baz istasyonları: OpenCelliD CSV varsa ondan; yoksa nüfusa orantılı tahmini yerleşim.
Fay izleri: yüzey kırılmasının elle sayısallaştırılmış YAKLAŞIK izi (görselleştirme ve
arıza olasılığı için; jeolojik doğruluk iddiası yoktur)."""
from dataclasses import dataclass
from pathlib import Path
import gzip, csv
import numpy as np
import tifffile

BBOX = (35.2, 35.8, 40.5, 39.0)          # lon_min, lat_min, lon_max, lat_max
RUPTURES = {
    "Mw 7,8 (Pazarcık) – Doğu Anadolu Fayı": [(36.10, 36.15), (36.35, 36.50), (36.63, 37.03), (36.85, 37.38),
                                              (37.30, 37.49), (37.64, 37.78), (38.05, 38.02), (38.60, 38.25)],
    "Mw 7,5 (Elbistan) – Çardak-Sürgü": [(36.50, 38.02), (37.20, 38.05), (37.85, 38.10)],
}
EPICENTERS = [(37.04, 37.17), (37.24, 38.08)]
CITIES = {"Antakya": (36.16, 36.20), "İskenderun": (36.17, 36.59), "Osmaniye": (36.25, 37.07),
          "Kahramanmaraş": (36.94, 37.58), "Gaziantep": (37.38, 37.07), "Kilis": (37.12, 36.72),
          "Adıyaman": (38.28, 37.76), "Malatya": (38.31, 38.35), "Şanlıurfa": (38.80, 37.16),
          "Diyarbakır": (40.24, 37.91), "Elazığ": (39.22, 38.67), "Adana": (35.32, 37.00)}
LAT0 = 37.4
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.57      # km / derece

def to_km(lon, lat):
    return (np.asarray(lon) - BBOX[0]) * KX, (np.asarray(lat) - BBOX[1]) * KY

@dataclass
class Region:
    pop: np.ndarray          # (ny, nx), satır 0 = güney
    lon: np.ndarray
    lat: np.ndarray
    dx_km: float
    dy_km: float

def load_worldpop(tif: Path) -> Region:
    with tifffile.TiffFile(tif) as t:
        p = t.pages[0]
        sx, sy, _ = p.tags["ModelPixelScaleTag"].value
        _, _, _, x0, y0, _ = p.tags["ModelTiepointTag"].value
        a = p.asarray()
    a = np.where(a < 0, 0, a).astype(float)
    lon = x0 + (np.arange(a.shape[1]) + 0.5) * sx
    lat = y0 - (np.arange(a.shape[0]) + 0.5) * sy
    i = (lat >= BBOX[1]) & (lat <= BBOX[3]); j = (lon >= BBOX[0]) & (lon <= BBOX[2])
    sub = a[np.ix_(i, j)][::-1]                      # güneyden kuzeye
    return Region(sub, lon[j], lat[i][::-1], sx * KX, sy * KY)

def sites_from_opencellid(path: Path, radios=("LTE", "NR", "UMTS", "GSM")):
    """OpenCelliD CSV(.gz): radio,mcc,net,area,cell,unit,lon,lat,range,... (başlıksız veya başlıklı)."""
    op = gzip.open if str(path).endswith(".gz") else open
    pts = []
    with op(path, "rt", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 8 or row[0] not in radios or row[1] != "286":
                continue
            lon, lat = float(row[6]), float(row[7])
            if BBOX[0] <= lon <= BBOX[2] and BBOX[1] <= lat <= BBOX[3]:
                pts.append((round(lon, 3), round(lat, 3)))    # aynı sahadaki hücreleri birleştir
    pts = np.array(sorted(set(pts)))
    return np.c_[to_km(pts[:, 0], pts[:, 1])]

def sites_estimated(reg: Region, n_sites, seed=11, rural_floor=0.15):
    """Nüfusa orantılı (karekök ağırlıklı) tahmini istasyon yerleşimi."""
    rng = np.random.default_rng(seed)
    w = np.sqrt(reg.pop) + rural_floor * np.sqrt(reg.pop.mean())
    w = np.where(reg.pop > 0, w, 0).ravel()
    idx = rng.choice(w.size, n_sites, replace=False, p=w / w.sum())
    iy, ix = np.unravel_index(idx, reg.pop.shape)
    x = (ix + rng.random(n_sites)) * reg.dx_km; y = (iy + rng.random(n_sites)) * reg.dy_km
    return np.c_[x, y]

def dist_to_ruptures_km(x, y):
    d = np.full(np.shape(x), np.inf)
    for pts in RUPTURES.values():
        px, py = to_km(*zip(*pts))
        for k in range(len(px) - 1):
            ax, ay, bx, by = px[k], py[k], px[k + 1], py[k + 1]
            vx, vy = bx - ax, by - ay
            t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
            d = np.minimum(d, np.hypot(x - ax - t * vx, y - ay - t * vy))
    return d

def fail_sites(sites, target_ratio=1600 / 3400, p0=0.95, seed=5):
    """p = p0·exp(-d/L); L, beklenen arıza oranı hedefi tutacak şekilde ikiye bölmeyle bulunur."""
    d = dist_to_ruptures_km(sites[:, 0], sites[:, 1])
    lo, hi = 1.0, 500.0
    for _ in range(60):
        L = (lo + hi) / 2
        if (p0 * np.exp(-d / L)).mean() < target_ratio: lo = L
        else: hi = L
    rng = np.random.default_rng(seed)
    up = rng.random(len(sites)) > p0 * np.exp(-d / L)
    return up, L

def site_radius_km(reg, sites, urban_density=1000.0, r_urban=1.0, r_rural=5.0):
    ix = np.clip((sites[:, 0] / reg.dx_km).astype(int), 0, reg.pop.shape[1] - 1)
    iy = np.clip((sites[:, 1] / reg.dy_km).astype(int), 0, reg.pop.shape[0] - 1)
    dens = reg.pop[iy, ix] / (reg.dx_km * reg.dy_km)
    return np.where(dens >= urban_density, r_urban, r_rural)

def coverage_mask(reg, sites, radii):
    ny, nx = reg.pop.shape
    cov = np.zeros((ny, nx), bool)
    for (sx, sy), r in zip(sites, radii):
        i0, i1 = int((sy - r) / reg.dy_km), int((sy + r) / reg.dy_km) + 1
        j0, j1 = int((sx - r) / reg.dx_km), int((sx + r) / reg.dx_km) + 1
        i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, ny), min(j1, nx)
        if i0 >= i1 or j0 >= j1: continue
        yy = (np.arange(i0, i1) + 0.5) * reg.dy_km; xx = (np.arange(j0, j1) + 0.5) * reg.dx_km
        cov[i0:i1, j0:j1] |= (xx[None, :] - sx) ** 2 + (yy[:, None] - sy) ** 2 <= r * r
    return cov
