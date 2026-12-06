"""Build ViMMS chemicals from the picked peaks of a single injection."""

import numpy as np

from vimms.Chromatograms import EmpiricalChromatogram, SplitGaussianChromatogram


def half_widths(times, intensity):
    """Interpolate both crossings nearest the apex at half its height."""
    apex = np.argmax(intensity)
    half = intensity[apex] / 2
    left = np.flatnonzero(intensity[:apex] <= half)
    right = np.flatnonzero(intensity[apex + 1:] <= half)
    if not len(left) or not len(right):
        return None
    i, j = left[-1], right[0] + apex + 1
    t0 = np.interp(half, intensity[i: i + 2], times[i: i + 2])
    t1 = np.interp(half, intensity[[j, j - 1]], times[[j, j - 1]])
    return times[apex] - t0, t1 - times[apex]


def overlapping_peaks(table, ppm):
    reserved = set()
    rows = list(table.sort_values("mz").itertuples())
    for i, a in enumerate(rows):
        for j in range(i + 1, len(rows)):
            b = rows[j]
            if b.mz - a.mz > (a.mz + b.mz) * ppm * 1e-6:
                break
            if a.rtmin <= b.rtmax and b.rtmin <= a.rtmax:
                reserved.update((a.Index, b.Index))
    return reserved


def _trace(matrix, mz, ppm, indices):
    low, high = mz * (1 - ppm * 1e-6), mz * (1 + ppm * 1e-6)
    signal, masses, slices = [], [], []
    for i in indices:
        m, y = matrix.spectra[i]
        a, b = m.searchsorted(low), m.searchsorted(high, side="right")
        z = y[a:b].sum(dtype=float)
        signal.append(z)
        masses.append(np.average(m[a:b], weights=y[a:b]) if z else mz)
        slices.append(slice(a, b))
    return np.array(signal), np.array(masses), slices


def fit_peak(matrix, row, ppm, shape, residual):
    lo = matrix.times.searchsorted(row.rtmin)
    hi = matrix.times.searchsorted(row.rtmax, side="right")
    if hi - lo < 6:
        return None, {"status": "short"}
    indices = np.arange(max(0, lo - 3), min(len(matrix.times), hi + 3))
    rt = matrix.times[lo:hi]
    intensity, masses, slices = _trace(matrix, row.mz, ppm, indices)
    start, end = lo - indices[0], hi - indices[0]
    obs = intensity[start:end]
    left = np.median(intensity[:start]) if start else obs[0]
    right = np.median(intensity[end:]) if end < len(indices) else obs[-1]
    baseline = np.interp(rt, rt[[0, -1]], [left, right])
    excess = np.maximum(obs - baseline, 0)
    apex = np.argmax(excess)
    widths = half_widths(rt, excess)
    if (
        widths is None
        or np.count_nonzero(excess) < 6
        or excess[apex] <= 0
        or excess[apex] < 0.25 * baseline[apex]
        or abs(rt[apex] - row.rt) > 6
    ):
        return None, {"status": "unsupported"}
    mzs = masses[start:end]
    assigned = np.trapezoid(excess, rt)
    if shape == "local":
        chrom = EmpiricalChromatogram(rt, mzs, excess)
        mz, height, begin = mzs.mean(), excess.max(), rt[0]
    else:
        chrom = SplitGaussianChromatogram(*widths)
        mz, height = np.average(mzs, weights=excess), assigned / np.trapezoid(
            chrom.intensities, chrom.rts
        )
        begin = rt[apex] - chrom.get_apex_rt()
    predicted = height * np.interp(rt - begin, chrom.rts, chrom.intensities, left=0, right=0)
    for i, sl, total, amount in zip(range(lo, hi), slices[start:end], obs, excess):
        if amount:
            residual[i][sl] *= max(0.0, 1 - amount / total)
    return (mz, begin, height, chrom), dict(
        status="fitted",
        fitted_apex=rt[apex],
        fitted_left=widths[0],
        fitted_right=widths[1],
        assigned_area=assigned,
        height=height,
        relative_rmse=np.sqrt(np.mean((predicted - excess) ** 2)) / excess.max(),
    )
