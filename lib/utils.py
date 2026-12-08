import numpy as np
from numba import njit, prange

@njit(parallel=True, fastmath=True)
def capacity_numba(transient_record: np.ndarray, steady_record: np.ndarray, upper99_s=None) -> np.ndarray:
    """
    transient_record : (n_steps1, n_bs, n_patterns) float64
    steady_record : (n_steps3, n_bs, n_patterns) float64 or None
    upper99s : (n_bs,) float64 or None
    returns
    --------
    capacity : (n_bs,) float64
    """
    n_steps1, n_scans, n_patterns = transient_record.shape
    k01 = max(0, int(np.ceil(0.01 * n_patterns)) - 1)        # 1-st-perc index

    capacity = np.zeros(n_scans)
    eps      = 1e-5

    for scan_idx in prange(n_scans):                                   # parallel over batches
        # --- 99-th percentile on the steady slice
        if upper99_s is None:
            steady   = steady_record[:, scan_idx, :].ravel()
            k99      = max(0, int(np.ceil(0.99 * steady.size)) - 1)
            upper99  = np.partition(steady, k99)[k99] + eps
        else:
            upper99 = upper99_s[scan_idx]

        # --- stream through time; no big temp arrays needed
        sum_crossings = 0.0
        cnt_crossings = 0

        # initialise diff_(t=0)
        prev = np.partition(transient_record[0, scan_idx, :], k01)[k01] - upper99

        for t in range(1, n_steps1):
            curr = np.partition(transient_record[t, scan_idx, :], k01)[k01] - upper99
            if prev >= 0.0 and curr < 0.0:                   # zero-crossing test
                sum_crossings += t - 1                       # position at prev step
                cnt_crossings += 1
            prev = curr

        if cnt_crossings:
            capacity[scan_idx] = sum_crossings / cnt_crossings      # average position

    return capacity


def snr_curve(transient_record: np.ndarray, steady_record: np.ndarray) -> np.ndarray:
    """Return SNR by age and scan, using the existing washed-out probe baseline.

    Records have shape (time, scan, probe). Familiar moments are taken across
    probes at each age; unfamiliar moments pool steady-state times and probes.
    SNR = (familiar_mean - unfamiliar_mean) / sqrt(familiar_var + unfamiliar_var),
    with population variances (ddof=0) and float64 accumulation.

    If both variances vanish, unequal means give signed infinity and equal
    means give zero (no separation). No epsilon changes the noise scale.
    """
    transient = np.asarray(transient_record)
    steady = np.asarray(steady_record)
    for name, record in (("transient_record", transient), ("steady_record", steady)):
        if record.ndim != 3 or any(size == 0 for size in record.shape):
            raise ValueError(f"{name} must have nonempty (time, scan, probe) axes.")
        if record.dtype.kind not in "fiu" or not np.isfinite(record).all():
            raise ValueError(f"{name} must contain finite real responses.")
    if transient.shape[1] != steady.shape[1]:
        raise ValueError("Transient and steady recordings must have the same scan count.")

    snr = np.empty(transient.shape[:2], dtype=np.float64)
    # Reduce one scan at a time to bound the temporary storage used by variance.
    for scan_idx in range(transient.shape[1]):
        familiar = transient[:, scan_idx, :]
        unfamiliar = steady[:, scan_idx, :]
        signal = familiar.mean(axis=1, dtype=np.float64) - unfamiliar.mean(dtype=np.float64)
        noise = np.sqrt(
            familiar.var(axis=1, dtype=np.float64) + unfamiliar.var(dtype=np.float64)
        )
        column = snr[:, scan_idx]
        np.divide(signal, noise, out=column, where=noise > 0)
        zero_noise = noise == 0
        column[zero_noise] = 0.0
        column[zero_noise & (signal > 0)] = np.inf
        column[zero_noise & (signal < 0)] = -np.inf
    return snr


def capacity_from_snr(snr: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Average pre-crossing ages for every downward SNR threshold crossing.

    Input has shape (age, scan). Equality is above threshold, as in
    capacity_numba. No interpolation is used; no downward crossing returns
    zero, including curves that stay above threshold for the entire window.
    Signed infinities from zero-variance responses are supported; NaNs are not.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("SNR threshold must be finite and positive.")
    snr = np.asarray(snr)
    if snr.ndim != 2 or any(size == 0 for size in snr.shape):
        raise ValueError("snr must have nonempty (age, scan) axes.")
    if snr.dtype.kind not in "fiu" or np.isnan(snr).any():
        raise ValueError("snr must contain real values without NaNs.")
    capacities = np.zeros(snr.shape[1], dtype=np.float64)
    for scan_idx in range(snr.shape[1]):
        above = snr[:, scan_idx] >= threshold
        crossings = np.flatnonzero(above[:-1] & ~above[1:])
        if crossings.size:
            capacities[scan_idx] = crossings.mean()
    return capacities


def capacity(transient_record: np.ndarray, steady_record: np.ndarray,
             upper99_s=None, *, metric: str = "quantile",
             snr_threshold: float = 1.0) -> np.ndarray:
    """Select the legacy 1%/99% quantile capacity or the SNR capacity.

    Both metrics return one value per scan and use the same crossing convention.
    upper99_s is used only by quantile capacity; SNR requires steady responses.
    """
    if metric == "quantile":
        return capacity_numba(transient_record, steady_record, upper99_s)
    if metric == "snr":
        return capacity_from_snr(snr_curve(transient_record, steady_record), snr_threshold)
    raise ValueError("metric must be 'quantile' or 'snr'.")
