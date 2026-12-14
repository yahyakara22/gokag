"""Büyük ızgaralar için FFT tabanlı greedy yerleşim (kapasite sınırlı, girişim mesafeli)."""
import numpy as np

def _disk(dx, dy, r):
    ny, nx = int(np.ceil(r / dy)), int(np.ceil(r / dx))
    yy, xx = np.mgrid[-ny:ny + 1, -nx:nx + 1]
    return ((xx * dx) ** 2 + (yy * dy) ** 2 <= r * r).astype(float)

def _conv_same(a, k):
    sh = (a.shape[0] + k.shape[0] - 1, a.shape[1] + k.shape[1] - 1)
    f = np.fft.irfft2(np.fft.rfft2(a, sh) * np.fft.rfft2(k, sh), sh)
    oy, ox = k.shape[0] // 2, k.shape[1] // 2
    return f[oy:oy + a.shape[0], ox:ox + a.shape[1]]

def place(active, people, dx, dy, n_uav, radius_km, capacity, min_sep_km=None):
    min_sep_km = radius_km if min_sep_km is None else min_sep_km
    K = _disk(dx, dy, radius_km)
    rem = active.copy()
    rem_people = people.copy()                 # henüz İHA sinyali almamış nüfus (ikincil ölçüt)
    eps = 1e-3 * capacity / max(people.max(), 1) / K.sum()
    allowed = np.ones(active.shape, bool)
    ny, nx = active.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    sig = np.zeros(active.shape, bool)
    out = []
    for _ in range(n_uav):
        # birincil: kapasite sınırlı hizmet; ikincil (eşitlik bozucu): sinyalsiz nüfus
        g = np.minimum(_conv_same(rem, K), capacity) + eps * _conv_same(rem_people, K)
        g[~allowed] = 0
        k = np.unravel_index(int(g.argmax()), g.shape)
        if g[k] <= 1e-6: break
        d2 = ((X - k[1]) * dx) ** 2 + ((Y - k[0]) * dy) ** 2
        disk = d2 <= radius_km ** 2
        D = rem[disk].sum(); served = min(capacity, D)
        rem[disk] *= (1 - served / D)
        sig |= disk
        rem_people[disk] = 0
        allowed &= d2 >= min_sep_km ** 2
        out.append(dict(ix=int(k[1]), iy=int(k[0]), x=(k[1] + 0.5) * dx, y=(k[0] + 0.5) * dy,
                        served_users=float(served), demand_in_circle=float(D)))
    return out, sig
