"""Score a long-form feature export against a generated benchmark's held-back truth."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

KEYS = ["sample_id", "feature_id"]
COORDS = ["mz", "rt_seconds"]
GROUP = "compound_group_id"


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


def _feature_columns(features, truth):
    required = KEYS + COORDS + ["area"]
    if missing := set(required).difference(features):
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    columns = required + ([GROUP] if GROUP in features else [])
    features = features[columns].copy().reset_index(drop=True)
    for key in KEYS + ([GROUP] if GROUP in features else []):
        values = features[key].astype("string")
        features[key] = values.mask(values.str.strip() == "")
    if features[KEYS].isna().any().any() or features.duplicated(KEYS).any():
        raise ValueError("Expected one nonempty feature ID per sample and feature")
    if not features.sample_id.isin(truth.sample_id).all():
        raise ValueError("Unknown sample_id in export")
    features = features.astype({k: float for k in COORDS + ["area"]})
    numeric = features[COORDS + ["area"]].to_numpy()
    if not np.isfinite(numeric).all() or (numeric < 0).any() or (numeric[:, 0] == 0).any():
        raise ValueError("Expected positive m/z and finite, nonnegative RT and area")
    return features


def _matches(truth, features, ppm, seconds):
    """Prioritise observable targets. Compare leftover detections to designed absences."""
    assignments = []
    for sample, targets in truth.groupby("sample_id"):
        peaks = features[features.sample_id == sample]
        for status in ["observed", "absent"]:
            refs = targets[targets.status == status]
            found, matched = match_peaks(
                peaks[COORDS].to_numpy(dtype=float),
                refs[COORDS].to_numpy(dtype=float),
                ppm,
                seconds,
                ppm=True,
            )
            assigned = peaks.index[found]
            assignments.extend(zip(refs.index[matched], assigned))
            peaks = peaks.drop(assigned)
    pairs = pd.DataFrame(assignments, columns=["truth_row", "export_row"])
    left = truth.rename_axis("truth_row").reset_index()
    right = features.rename_axis("export_row").reset_index()
    result = left.merge(pairs, how="left").merge(
        right, on=["sample_id", "export_row"], how="outer", suffixes=("_true", "_reported")
    )
    detected = result.export_row.notna()
    result["result"] = np.select(
        [
            result.status.isna(),
            result.status.eq("absent") & detected,
            result.status.eq("observed") & detected,
            result.status.eq("observed"),
        ],
        ["extra", "detected_at_absence", "matched", "missed"],
        default="no_detection",
    )
    return result.drop(columns=["truth_row", "export_row"])


def _pairs(df, keys):
    sizes = df.groupby(keys).size()
    return int((sizes * (sizes - 1) // 2).sum())


def _divide(n, d):
    return n / d if d else None


def _group_scores(matched, expected, predicted, within):
    # Alignment uses ion pairs across samples. A feature or true ion occurs at
    # most once per sample. Compound grouping compares ions within each sample.
    correct = _pairs(matched, within + [expected, predicted])
    true_pairs = _pairs(matched, within + [expected])
    reported_pairs = _pairs(matched, within + [predicted])
    return dict(
        precision=_divide(correct, reported_pairs),
        recall=_divide(correct, true_pairs),
        split_pairs=true_pairs - correct,
        merged_pairs=reported_pairs - correct,
    )


def evaluate(truth, features, ppm=10, seconds=3):
    """Return the summary, row-level assignments and per-compound quantification."""
    truth = truth.reset_index(drop=True)
    features = _feature_columns(features, truth)
    rows = _matches(truth, features, ppm, seconds)
    hits = rows[rows.result == "matched"]
    observed = int(truth.status.eq("observed").sum())
    absent_hits = int(rows.result.eq("detected_at_absence").sum())
    summary = dict(
        detected=len(hits),
        missed=observed - len(hits),
        extra=len(features) - len(hits),
        detections_at_designed_absence=absent_hits,
        detection_precision=_divide(len(hits), len(features)),
        detection_recall=_divide(len(hits), observed),
        alignment=_group_scores(hits, "ion_id", "feature_id", []),
        ion_grouping=(
            _group_scores(hits, "compound_id", GROUP, ["sample_id"]) if GROUP in features else None
        ),
    )
    primary = rows[(rows.adduct == "M+H") & (rows.isotope == "Mono")]
    ratios = primary[["compound_id", "designed_ratio"]].drop_duplicates().set_index("compound_id")
    medians = primary.groupby(["compound_id", "condition"]).area_reported.median().unstack()
    counts = primary.groupby(["compound_id", "condition"]).area_reported.count().unstack()
    for condition in ["case", "control"]:
        ratios[f"{condition}_n"] = counts[condition]
        ratios[f"{condition}_median_area"] = medians[condition]
    ratios["measured_ratio"] = ratios.case_median_area / ratios.control_median_area.replace(
        0, np.nan
    )
    positive = (ratios.measured_ratio > 0) & (ratios.designed_ratio > 0)
    ratios.loc[positive, "log2_ratio_error"] = np.log2(
        ratios.loc[positive, "measured_ratio"] / ratios.loc[positive, "designed_ratio"]
    )
    return summary, rows, ratios.reset_index()


def score(truth_dir, export, out, ppm=10, seconds=3):
    truth = pd.read_csv(Path(truth_dir) / "ions.csv")
    features = pd.read_csv(export, dtype={key: "string" for key in KEYS + [GROUP]})
    summary, matches, ratios = evaluate(truth, features, ppm, seconds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    matches.to_csv(out / "matches.csv", index=False)
    ratios.to_csv(out / "quantification.csv", index=False)
    return summary, matches, ratios


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ppm", type=float, default=10)
    parser.add_argument("--rt-seconds", type=float, default=3)
    args = parser.parse_args()
    summary, _, _ = score(args.truth, args.export, args.out, args.ppm, args.rt_seconds)
    print(json.dumps(summary, indent=2))
