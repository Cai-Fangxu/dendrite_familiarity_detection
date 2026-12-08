"""Independent Gaussian integration of selected-pair spherical R7 rates."""

import numpy as np

from theory_check.common.spherical import amplitudes


MOMENT_NAMES = ("C_rs", "C_rr", "C_ss", "F_rs", "F_sr", "F_rr", "F_ss")


def pair_overlaps(weights, pairs):
    """Compute only the requested Gram entries, without forming the full matrix."""
    r, s = np.asarray(pairs).T
    return np.sum(weights[r] * weights[s], axis=-1)


def gaussian_factor(weights):
    """Return B with B B.T = W W.T, using at most min(nd, ns) Gaussian draws.

    QR reduces sampling cost when ns > nd without a pseudoinverse, eigenvalue
    cutoff, or modification of a singular Gram matrix. For nd > ns, W itself
    is already the smaller factor.
    """
    if weights.shape[0] < weights.shape[1]:
        return np.linalg.qr(weights.T, mode="r").T
    return weights


def r7_samples(u, a, q, pairs):
    """Return the seven moment integrands and their joint R7 rate integrand."""
    r, s = np.asarray(pairs).T
    ar, ass, ur, us = a[:, r], a[:, s], u[:, r], u[:, s]
    moments = np.stack((ar * ass, ar**2, ass**2, ar * us, ass * ur,
                        ar * ur, ass * us), axis=-1)
    c_rs, c_rr, c_ss, f_rs, f_sr, f_rr, f_ss = np.moveaxis(moments, -1, 0)
    rate = c_rs + f_rs + f_sr - q * (f_rr + f_ss + (c_rr + c_ss) / 2)
    return moments, rate


def estimate_rates(weights, rule, pairs, rng, samples, batch_size):
    """Estimate R7 and its MC SE from fresh Gaussian draws at one actual state.

    The variance is measured on the combined integrand, retaining covariance
    between all seven moments. Batches limit memory; they do not define the
    independent observations. No learning patterns enter this calculation.
    """
    if rule.is_decay:
        raise ValueError("R7 requires a spherical learning rule")
    if samples < 2 or batch_size < 1:
        raise ValueError("Use at least two Gaussian samples and a positive batch size")
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise FloatingPointError("Nonfinite frozen weights")
    factor = gaussian_factor(weights)
    q = pair_overlaps(weights, pairs)
    mean, m2 = np.zeros(len(pairs)), np.zeros(len(pairs))
    moment_sum = np.zeros((len(pairs), len(MOMENT_NAMES)))
    count = 0
    while count < samples:
        size = min(batch_size, samples - count)
        u = rng.normal(size=(size, factor.shape[1])) @ factor.T
        moments, rates = r7_samples(u, amplitudes(u, rule), q, pairs)
        if not np.isfinite(moments).all() or not np.isfinite(rates).all():
            raise FloatingPointError("Nonfinite Gaussian integrands; inspect learning parameters")
        batch_mean = rates.mean(axis=0)
        delta = batch_mean - mean
        total = count + size
        m2 += np.sum((rates - batch_mean)**2, axis=0) + delta**2 * count * size / total
        mean += delta * size / total
        moment_sum += moments.sum(axis=0)
        count = total
    return dict(rate=mean, se=np.sqrt(m2 / (samples - 1) / samples),
                moments=moment_sum / samples)


def summarize_replicates(empirical, empirical_se, predicted, theory_se):
    """Average conditional estimates across saved states, separately per stage/pair.

    Both propagated errors are conditional on the actual saved training states.
    Between-state variation is recorded separately for both predictions and
    measurements; it is not the precision of a fixed-state fork measurement.
    """
    count = len(empirical)
    if count < 2:
        raise ValueError("At least two independent training replicates are required")
    return dict(empirical_mean=np.mean(empirical, axis=0),
                empirical_se=np.sqrt(np.sum(empirical_se**2, axis=0)) / count,
                empirical_between_replicate_se=np.std(empirical, axis=0, ddof=1) / np.sqrt(count),
                theory_mean=np.mean(predicted, axis=0),
                theory_mc_se=np.sqrt(np.sum(theory_se**2, axis=0)) / count,
                theory_between_replicate_se=np.std(predicted, axis=0, ddof=1) / np.sqrt(count))
