"""Blindly rank features for ten follow-up slots, then audit against independent evidence."""

import numpy as np
import pandas as pd


def rank_features(features, samples, budget=10):
    """Rank by absolute log2 median area change, requiring detection in half of either arm."""
    if set(samples.condition) != {"case", "control"}:
        raise ValueError("Ranking requires both case and control samples with explicit labels")
    if samples.sample_id.isna().any() or samples.sample_id.duplicated().any():
        raise ValueError("Expected one row per sample ID")
    values = features[samples.sample_id].to_numpy(float)
    case = samples.condition.eq("case").to_numpy()
    detected = np.isfinite(values) & (values > 0)
    keep = (detected[:, case].mean(axis=1) >= 0.5) | (detected[:, ~case].mean(axis=1) >= 0.5)
    values = np.where(detected, values, 0.0)
    cases, controls = np.median(values[:, case], axis=1), np.median(values[:, ~case], axis=1)
    floor = np.quantile(values[detected], 0.1) / 2 if keep.any() else np.nan
    ranked = features.loc[keep, ["feature_id", "mz", "rt", "shape", "abundance"]].copy()
    ranked["log2_change"] = np.log2((cases[keep] + floor) / (controls[keep] + floor))
    ranked["score"] = abs(ranked.log2_change)
    ranked["area"] = np.maximum(cases, controls)[keep]
    ranked = ranked.sort_values(["score", "area", "feature_id"], ascending=[False, False, True])
    slots = []
    for method in ("individual", "shape", "abundance"):
        reps = ranked
        if method != "individual":
            reps = ranked[ranked[method].isna() | ~ranked[method].duplicated()]
        slots.append(
            reps.head(budget).assign(method=method, slot=np.arange(min(len(reps), budget)) + 1)
        )
    return pd.concat(slots, ignore_index=True)


def assign_targets(ranked, features, samples, truth, ppm, *, restrict_to_injection=True):
    """Match positive detections on the acquisition clock, then assign each ranked feature once.

    Credit requires at least one eligible ion match, one parent across all matches,
    and no flagged interference. A detection with no candidate supplies no evidence.
    """
    peaks = features.set_index("feature_id").loc[ranked.feature_id.unique()]
    parent = np.full(len(peaks), None, dtype=object)
    ambiguous = np.zeros(len(peaks), dtype=bool)
    for sample in samples.sample_id:
        detected = peaks[sample].gt(0).to_numpy()
        mz = peaks[f"mz__{sample}"].to_numpy(float)
        rt = peaks[f"rt__{sample}"].to_numpy(float)
        if np.any(detected & ~(np.isfinite(mz) & np.isfinite(rt))):
            raise ValueError(f"Missing original XCMS coordinates for a detection in {sample}")
        candidates = truth[truth.sample_id == sample] if restrict_to_injection else truth
        for ion in candidates.itertuples():
            match = detected & (abs(mz - ion.mz) <= mz * ppm * 1e-6) & (abs(rt - ion.rt) <= 4)
            ambiguous[match] |= ion.ambiguous | (
                pd.notna(parent[match]) & (parent[match] != ion.parent)
            )
            parent[match] = ion.parent
    parent[ambiguous] = None
    selected = ranked.copy()
    selected["parent"] = selected.feature_id.map(pd.Series(parent, index=peaks.index))
    selected["changing"] = selected.parent.isin(truth.loc[truth.changing, "parent"])
    return selected


def apple_evidence(markers, standards):
    """Verify published marker ions in either authentic mixture using adjacent MS1 scans."""
    rows = []
    for r in markers.itertuples():
        supported = False
        for matrix in standards:
            start = matrix.times.searchsorted(r.rt - 4)
            stop = matrix.times.searchsorted(r.rt + 4, "right")
            heights = matrix.ion_trace(r.mz, 20, slice(start, stop))
            if len(heights) >= 3 and np.convolve(heights >= 10, np.ones(3), "valid").max() == 3:
                supported = True
        rows.append(supported)
    return markers.assign(supported=rows)
