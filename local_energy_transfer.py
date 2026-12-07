import numpy as np
from pyspedas import get_data 

def boxcar_averager(data_times, data, interp_times):
  '''
  Boxcar averages data onto interp_times. Each window is centred on the
  insertion index of the target time in data_times (np.searchsorted), with
  width set by the ratio of the median spacings of interp_times and data_times.

  Parameters
  ----------
  data_times : array-like
      Timestamps corresponding to data points
  data : array-like
      Data array to be averaged (first axis should match length of data_times)
  interp_times : array-like
      Target timestamps for interpolated/averaged output

  Returns
  -------
  interp_times : ndarray
    Input interpolation times (returned for convenience)
  averaged : ndarray
    Boxcar averaged data at interp_times

  Raises
  ------
  ValueError
    If inputs are invalid (empty, mismatched dimensions, non-monotonic)
  TypeError
    If inputs cannot be converted to numpy arrays
  '''

  # Input validation and conversion
  try:

    data_times = np.asarray(data_times)
    data = np.asarray(data)
    interp_times = np.asarray(interp_times)

  except (ValueError, TypeError) as e:

    raise TypeError(f"Could not convert inputs to numpy arrays: {e}")

  # Check dimensions
  if data_times.ndim != 1:

      raise ValueError(f"data_times must be 1D, got {data_times.ndim}D")

  if interp_times.ndim != 1:

      raise ValueError(f"interp_times must be 1D, got {interp_times.ndim}D")

  if data.shape[0] != len(data_times):

      raise ValueError(
          f"First dimension of data ({data.shape[0]}) must match "
          f"length of data_times ({len(data_times)})"
        )
    
  # Check for sufficient data points
  if len(data_times) < 2:

      raise ValueError("data_times must have at least 2 points to compute differences")

  if len(interp_times) < 2:

      raise ValueError("interp_times must have at least 2 points to compute differences")
    
  # Check for monotonicity (important for searchsorted)
  if not np.all(np.diff(data_times) > 0):

      raise ValueError("data_times must be strictly monotonically increasing")

  if not np.all(np.diff(interp_times) > 0):

      raise ValueError("interp_times must be strictly monotonically increasing")

  # Compute time steps
  dt1 = np.median(np.diff(data_times))
  dt2 = np.median(np.diff(interp_times))

  # Compute window width
  width = int(round(dt2 / dt1))

  if width < 1:

      raise ValueError(
          f"Computed window width ({width}) is less than 1. "
          f"interp_times spacing (dt2={dt2:.3e}) may be too small "
          f"compared to data_times spacing (dt1={dt1:.3e})"
        )

  half = width // 2

  # Find nearest indices
  idx1 = np.searchsorted(data_times, interp_times)

  idx1 = np.clip(idx1, 0, len(data_times) - 1)

  # Initialize output array
  averaged = np.zeros((len(interp_times),) + data.shape[1:])

  # Perform averaging
  for i, centre_idx in enumerate(idx1):

    start = max(centre_idx - half, 0)
    end = min(centre_idx + half + 1, len(data))

    # Additional check for empty window (shouldn't happen, but defensive)
    if end <= start:
      raise RuntimeError(
        f"Empty averaging window at index {i}: start={start}, end={end}"
            )

    averaged[i] = np.mean(data[start:end], axis = 0)

  return interp_times, averaged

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
