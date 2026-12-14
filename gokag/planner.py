"""Greedy en çok kapsama yerleşimi: her İHA için kapasite sınırlı hizmet."""
import numpy as np

def place_uavs(sc, demand_mask, n_uav, radius_km, capacity_users, active_ratio=0.05, cand_step_km=1.0,
               min_sep_km=None):
    """min_sep_km: yörüngeler arası en küçük mesafe (girişimi sınırlar); varsayılan = kapsama yarıçapı."""
    min_sep_km = radius_km if min_sep_km is None else min_sep_km
    X, Y = np.meshgrid(sc.x, sc.y)
    active = sc.pop * active_ratio * demand_mask          # anlık aktif kullanıcı talebi
    people = sc.pop * demand_mask
    cx = np.arange(cand_step_km / 2, sc.x.max() + sc.cell_km / 2, cand_step_km)
    cy = np.arange(cand_step_km / 2, sc.y.max() + sc.cell_km / 2, cand_step_km)
    cand = np.array([(a, b) for b in cy for a in cx])
    flatX, flatY = X.ravel(), Y.ravel()
    members = [np.flatnonzero((flatX - a) ** 2 + (flatY - b) ** 2 <= radius_km ** 2) for a, b in cand]
    rem = active.ravel().copy()
    sig = np.zeros(rem.size, bool)
    chosen = []
    allowed = np.ones(len(cand), bool)
    for _ in range(n_uav):
        gains = np.array([min(capacity_users, rem[m].sum()) for m in members])
        gains[~allowed] = 0
        k = int(gains.argmax())
        if gains[k] <= 0:
            break
        m = members[k]
        D = rem[m].sum()
        served = min(capacity_users, D)
        rem[m] *= (1 - served / D)
        sig[m] = True
        allowed &= np.hypot(cand[:, 0] - cand[k, 0], cand[:, 1] - cand[k, 1]) >= min_sep_km
        chosen.append(dict(x=float(cand[k, 0]), y=float(cand[k, 1]), served_users=float(served),
                           demand_in_circle=float(D)))
    total_active = active.sum()
    return dict(
        stations=chosen,
        served_users=float(sum(c["served_users"] for c in chosen)),
        total_active_demand=float(total_active),
        signal_population=float(people.ravel()[sig].sum()),
        uncovered_population=float(people.sum()),
        signal_mask=sig.reshape(X.shape),
    )
