"""Hava-yer kapsama modeli: Al-Hourani, Kandeepan & Lardner (2014), IEEE WCL 3(6)."""
import math

ENV = {  # a, b, eta_LoS, eta_NLoS (dB)
    "kirsal": (4.88, 0.43, 0.1, 21.0),
    "kentsel": (9.61, 0.16, 1.0, 20.0),
    "yogun_kentsel": (12.08, 0.11, 1.6, 23.0),
}

def fspl_db(d_m, f_mhz):
    return 20 * math.log10(d_m) + 20 * math.log10(f_mhz) - 27.55

def path_loss_db(h_m, r_m, f_mhz, env):
    a, b, e_los, e_nlos = ENV[env]
    d = math.hypot(h_m, r_m)
    theta = math.degrees(math.atan2(h_m, r_m))
    p_los = 1 / (1 + a * math.exp(-b * (theta - a)))
    return fspl_db(d, f_mhz) + p_los * e_los + (1 - p_los) * e_nlos

def mapl_db(bw_hz=1.8e6, sinr_db=5.0, ue_tx_dbm=23, uav_tx_dbm=37, prb_total=50, prb_used=10,
            uav_ant_dbi=5, cable_db=1, body_db=3, nf_bs=5, nf_ue=7, margin_db=7):
    """Veri servisi için izin verilen en büyük yol kaybı (UL ve DL'nin küçüğü)."""
    noise = -174 + 10 * math.log10(bw_hz)
    ul = ue_tx_dbm - body_db + uav_ant_dbi - cable_db - (noise + nf_bs + sinr_db)
    dl_tx = uav_tx_dbm - 10 * math.log10(prb_total / prb_used)
    dl = dl_tx + uav_ant_dbi - cable_db - body_db - (noise + nf_ue + sinr_db)
    return min(ul, dl) - margin_db

def horizon_km(h1_m, h2_m=1.5):
    return 4.12 * (math.sqrt(h1_m) + math.sqrt(h2_m))

def radius_km(h_m, f_mhz=800, env="kentsel", mapl=None, step_m=10.0):
    mapl = mapl_db() if mapl is None else mapl
    r = 0.0
    while r < 100e3 and path_loss_db(h_m, r + step_m, f_mhz, env) <= mapl:
        r += step_m
    return min(r / 1000, horizon_km(h_m))
