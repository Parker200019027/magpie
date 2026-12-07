import numpy as np
from pyspedas import get_data 


def let(velocity, b_field, density, scale):
    '''
    Local energy transfer (LET) rate, eps_dt(t) = (eps+ + eps-) / 2,
    following Sorriso-Valvo et al. (2018): https://arxiv.org/pdf/1712.09825

    velocity : tplot name of bulk velocity in km/s (assuming spintone already subtracted)
    b_field  : tplot name of magnetic field in nT (|B| column ignored if present)
    density  : tplot name of number density in cm^-3
    scale    : spatial scale in metres

    Returns
    -------
    t_eps : times of each increment start t, for v(t + dt) - v(t)
    eps   : LET in J kg^-1 s^-1 (= m^2 s^-3)
    '''

    # --- Load everything onto the velocity time grid -----------------------
    v = get_data(velocity)
    t = v.times
    V = v.y[:, 0:3]                                    # km/s

    n = get_data(density)
    n_v = np.interp(t, n.times, n.y)                   # cm^-3, on velocity times

    b = get_data(b_field)
    B = boxcar_averager(b.times, b.y[:, 0:3], t)[1]    # nT, on velocity times
    b_alf = 21.8 * B / np.sqrt(n_v)[:, None]           # Alfven units, km/s

    # --- Mean flow direction and Taylor-hypothesis lag ---------------------
    V0_vec = np.nanmean(V, axis=0)                     # <v>, one vector for the interval
    V0 = np.linalg.norm(V0_vec)                        # |<v>|, km/s
    e = V0_vec / V0                                    # unit vector along the mean flow

    dt = np.median(np.diff(t))
    tau = (scale / 1e3) / V0                           # scale m -> km, tau in s
    lag = int(round(tau / dt))
    if lag < 1:
        raise ValueError(f'scale gives lag < 1 sample (tau = {tau:.3g} s, dt = {dt:.3g} s)')
    Dt = lag * dt                                      # actual time lag after rounding

    # --- Increments: x(t + Dt) - x(t) --------------------------------------
    dv = V[lag:] - V[:-lag]
    db = b_alf[lag:] - b_alf[:-lag]

    dv2 = np.sum(dv**2, axis=1)                        # |dv|^2
    db2 = np.sum(db**2, axis=1)                        # |db|^2
    dv_par = dv @ e                                    # dv projected on mean flow
    db_par = db @ e                                    # db projected on the SAME direction
    dvdb = np.sum(dv * db, axis=1)                     # dv . db at each timestamp

    # --- LET: (eps+ + eps-)/2 = [dv_par(|dv|^2+|db|^2) - 2 db_par(dv.db)] / (Dt V0)
    eps = (dv_par * (dv2 + db2) - 2 * db_par * dvdb) / (Dt * V0)   # km^2 s^-3
    eps *= 1e6                                                     # -> m^2 s^-3

    return t[:-lag], eps
