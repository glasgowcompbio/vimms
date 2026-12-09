"""Collect the compact notebook inputs and compare against the reported aggregate counts."""

import hashlib
import json
import shutil

import pandas as pd

from .hybrid_inputs import REFERENCE


def collect(output, designs):
    result = output / "report"
    result.mkdir(exist_ok=True)

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    raw_inputs = pd.read_csv(REFERENCE / "hybrid_inputs.csv")[["file", "sha256"]]
    raw_inputs.to_csv(result / "input_checksums.csv", index=False)
    checksums = {p.name: digest(p) for p in sorted((output / "bounds").glob("*.csv"))}
    settings = {
        "bound_checksums": checksums,
        "xcms_script_sha256": digest(REFERENCE / "hybrid_xcms.R"),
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
    previous = pd.read_csv(REFERENCE / "earlier_shortlists.csv")
    counts = scores.merge(previous, on=keys, how="left", validate="one_to_one")
    counts["difference"] = counts.distinct_changes - counts.earlier_count
    counts.to_csv(result / "comparison.csv", index=False)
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
