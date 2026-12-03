import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def match_peaks(query, reference, mz_tol, rt_tol, *, ppm=False):
    """Match as many (m/z, RT) pairs as possible, then minimise scaled distance.

    Return positional indices into the two arrays. Each peak can occur once.
    A tolerance of zero requires exact equality on that axis.
    """
    tolerances = np.asarray([mz_tol, rt_tol], dtype=float)
    if not np.all(np.isfinite(tolerances) & (tolerances >= 0)):
        raise ValueError("Peak tolerances must be finite and nonnegative")
    differences = np.abs(np.subtract(query[:, None, :], reference[None, :, :], dtype=float))
    if ppm:
        differences[:, :, 0] *= 1e6 / reference[:, 0]
    allowed = (differences <= tolerances).all(axis=2)
    distances = (differences / np.where(tolerances == 0, 1, tolerances)).sum(axis=2)
    # Each legal distance is at most two. One forbidden match must cost more
    # than all legal matches combined, even for a rectangular assignment.
    penalty = 2 * min(allowed.shape) + 1
    rows, cols = linear_sum_assignment(np.where(allowed, distances, penalty))
    keep = allowed[rows, cols]
    return rows[keep], cols[keep]


def join_align(
    peaks: pd.DataFrame, mz_tol: float, rt_tol: float, return_labels: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Align samples by m/z and RT with at most one peak per sample per group.

    Compare each sample to the existing group centroids in one assignment.
    Return the intensity matrix and, if requested, the original peaks with group IDs.
    """
    required = {"sample", "mz", "rt", "intensity"}
    if not required <= set(peaks.columns):
        raise ValueError(f"Input peaks must contain columns {required}")

    if peaks["sample"].isna().any():
        raise ValueError("Every peak needs a sample name")

    peaks = peaks.sort_values(["mz", "rt"], kind="stable").reset_index(drop=True)
    labels = np.empty(len(peaks), dtype=int)
    sums = np.empty((0, 2))
    counts = np.empty(0, dtype=int)
    for _, sample in peaks.groupby("sample", sort=True):
        points = sample[["mz", "rt"]].to_numpy(dtype=float)
        matched, groups = match_peaks(points, sums / counts[:, None], mz_tol, rt_tol)
        sums[groups] += points[matched]
        counts[groups] += 1
        labels[sample.index[matched]] = groups

        new = np.ones(len(points), dtype=bool)
        new[matched] = False
        labels[sample.index[new]] = np.arange(len(sums), len(sums) + new.sum())
        sums = np.vstack((sums, points[new]))
        counts = np.concatenate((counts, np.ones(new.sum(), dtype=int)))

    peaks["group"] = labels
    aligned = peaks.pivot(index="group", columns="sample", values="intensity").fillna(0)
    if return_labels:
        return aligned, peaks
    return aligned
