"""Rank precursor targets, score their assignments and assemble the shortlist study report."""

import hashlib
import json
import shutil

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


def score_digital_acquisition(directory, ppm, truth):
    """Credit the same blind shortlist under injection-specific and pooled spike evidence."""
    samples = pd.read_csv(directory / "samples.csv")
    features = pd.read_csv(directory / "features.csv")
    ranked = rank_features(features, samples)
    selected = assign_targets(ranked, features, samples, truth, ppm)
    pooled = assign_targets(ranked, features, samples, truth, ppm, restrict_to_injection=False)
    selected.assign(pooled_parent=pooled.parent, pooled_changing=pooled.changing).to_csv(
        directory / "slots.csv", index=False
    )


def score_apple_contrast(directory, markers):
    """Score each real contrast once with strict and expanded standard-ion evidence."""
    # Monoisotopic protonated masses; cyanidin galactoside is intrinsically charged.
    intact = {
        "res": 229.0859,
        "querc": 303.0499,
        "cat": 291.0863,
        "epicat": 291.0863,
        "cy3gal": 449.1078,
        "phlorid": 437.1442,
        "querc3rham": 449.1078,
        "querc3gal": 465.1028,
        "querc3glc": 465.1028,
    }
    samples = pd.read_csv(directory / "samples.csv")
    features = pd.read_csv(directory / "features.csv")
    ranking = rank_features(features, samples, budget=len(features))
    supported_ranks = []
    for evidence in ["expanded", "intact"]:
        truth = markers.loc[markers.supported].assign(changing=True, ambiguous=False)
        if evidence == "intact":
            mass = truth.parent.map(intact)
            gates = [
                abs(truth.mz - (mass + adduct + isotope)) <= truth.mz * 20e-6
                for adduct in (0, 21.98194, 37.95588)
                for isotope in (0, 1.003355, 2.00671)
            ]
            truth = truth[np.logical_or.reduce(gates)]
        assigned = assign_targets(
            ranking, features, samples, truth, 20, restrict_to_injection=False
        )
        hits = assigned.loc[assigned.parent.notna()].groupby("method").slot.min()
        first = hits.reindex(ranking.method.unique()).rename("first_rank").rename_axis("method")
        supported_ranks.append(first.reset_index().assign(evidence=evidence))
        assigned.loc[assigned.slot <= 10].to_csv(directory / f"{evidence}_slots.csv", index=False)
    pd.concat(supported_ranks).to_csv(directory / "standard_ranks.csv", index=False)


def collect(output, designs, reference):
    """Gather the targets and measurements needed to rerun the notebook from a saved report."""
    result = output / "report"
    result.mkdir(exist_ok=True)

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    raw_inputs = pd.read_csv(reference / "hybrid_inputs.csv")[["file", "sha256"]]
    raw_inputs.to_csv(result / "input_checksums.csv", index=False)
    checksums = {p.name: digest(p) for p in sorted((output / "bounds").glob("*.csv"))}
    settings = {
        "bound_checksums": checksums,
        "xcms_script_sha256": digest(reference / "hybrid_xcms.R"),
    }
    (result / "processing.json").write_text(json.dumps(settings, indent=2) + "\n")
    slots, observations, manifests = [], [], {}
    samples, truth = [], []
    for design in designs:
        root = output / design.name
        manifests[design.name] = json.loads((root / "design.json").read_text())
        manifests[design.name]["ppm"] = design.ppm
        manifests[design.name]["panel"] = pd.read_csv(root / "panel.csv").to_dict("records")
        samples.append(pd.read_csv(root / "design_samples.csv").assign(cohort=design.name))
        truth.append(pd.read_csv(root / "truth.csv.gz").assign(cohort=design.name))
        for mode in ("measured", "reconstructed", "peaks_only"):
            directory = root / mode
            selected = pd.read_csv(directory / "slots.csv")
            slots.append(selected.assign(cohort=design.name, matrix=mode, evidence="simulation"))
            features = pd.read_csv(directory / "features.csv")
            observations.append(
                features[features.feature_id.isin(selected.feature_id)].assign(
                    cohort=design.name, matrix=mode
                )
            )
    for group in (1, 2, 3):
        name = f"apple_real_{group}"
        for evidence in ("expanded", "intact"):
            meta = dict(cohort=name, matrix="instrument", evidence=evidence)
            slots.append(pd.read_csv(output / name / f"{evidence}_slots.csv").assign(**meta))
    ranks = [
        pd.read_csv(output / f"apple_real_{g}" / "standard_ranks.csv").assign(contrast=g)
        for g in (1, 2, 3)
    ]
    pd.concat(ranks).to_csv(result / "apple_marker_ranks.csv", index=False)
    slots = pd.concat(slots, ignore_index=True)
    keys = ["cohort", "matrix", "evidence", "method"]
    grouped = slots.groupby(keys)
    scores = grouped.size().rename("selected").to_frame()
    for prefix in ("", "pooled_"):
        matched = slots[slots[f"{prefix}changing"].eq(True)]
        counts = matched.groupby(keys)[f"{prefix}parent"].nunique()
        scores[f"{prefix}distinct_changes"] = counts.reindex(scores.index, fill_value=0)
    scores = scores.reset_index()
    scores.loc[scores.evidence != "simulation", "pooled_distinct_changes"] = pd.NA
    scores.to_csv(result / "comparison.csv", index=False)
    window = output / "dialysate_window" / "measured"
    pd.read_csv(window / "features.csv").to_csv(result / "example_features.csv.gz", index=False)
    alignment = []
    for mode in ("measured", "reconstructed", "peaks_only"):
        directory = output / "apple_window" / mode
        failed = (directory / "alignment_failure.txt").exists()
        if not failed and not (directory / "obiwarp.csv").exists():
            raise ValueError(f"Missing apple-window alignment outcome for {mode}")
        alignment.append(
            {
                "matrix": mode,
                "obiwarp": "failed" if failed else "completed",
                "scored_alignment": "recorded",
            }
        )
    pd.DataFrame(alignment).to_csv(result / "alignment.csv", index=False)
    slots.to_csv(result / "slots.csv.gz", index=False)
    pd.concat(observations).to_csv(result / "selected_peaks.csv.gz", index=False)
    pd.concat(samples, ignore_index=True).to_csv(result / "design_samples.csv", index=False)
    pd.concat(truth, ignore_index=True).to_csv(result / "spike_truth.csv.gz", index=False)
    (result / "designs.json").write_text(json.dumps(manifests, indent=2) + "\n")
    for name in ["chromatogram.csv.gz", "scan_checks.json"]:
        shutil.copyfile(output / "fidelity" / name, result / name)
    fidelity = []
    for name in ("local", "split_gaussian"):
        metrics = pd.read_csv(output / "fidelity" / f"{name}_fidelity.csv.gz")
        fidelity.append(
            dict(model=name, n=len(metrics), **metrics.median(numeric_only=True).to_dict())
        )
    pd.DataFrame(fidelity).to_csv(result / "fidelity.csv", index=False)
    shutil.copyfile(output / "apple_standard_evidence.csv", result / "apple_standard_evidence.csv")
    return result
