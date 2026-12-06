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
    scores, slots, manifests = [], [], {}
    samples, truth = [], []
    for design in designs:
        root = output / design.name
        manifests[design.name] = json.loads((root / "design.json").read_text())
        manifests[design.name]["ppm"] = design.ppm
        manifests[design.name]["panel"] = pd.read_csv(root / "panel.csv").to_dict("records")
        samples.append(pd.read_csv(root / "design_samples.csv").assign(cohort=design.name))
        truth.append(pd.read_csv(root / "truth.csv.gz").assign(cohort=design.name))
        scores.append(
            pd.read_csv(root / "scores.csv").assign(cohort=design.name, evidence="simulation")
        )
        for mode in ("measured", "reconstructed", "peaks_only"):
            slots.append(
                pd.read_csv(root / mode / "slots.csv").assign(
                    cohort=design.name, matrix=mode, evidence="simulation"
                )
            )
    for group in (1, 2, 3):
        name = f"apple_real_{group}"
        for evidence in ("expanded", "intact"):
            meta = dict(cohort=name, matrix="instrument", evidence=evidence)
            scores.append(pd.read_csv(output / name / f"{evidence}_scores.csv").assign(**meta))
            slots.append(pd.read_csv(output / name / f"{evidence}_slots.csv").assign(**meta))
    ranks = [
        pd.read_csv(output / f"apple_real_{g}" / "standard_ranks.csv").assign(contrast=g)
        for g in (1, 2, 3)
    ]
    pd.concat(ranks).to_csv(result / "apple_marker_ranks.csv", index=False)
    scores = pd.concat(scores, ignore_index=True)
    slots = pd.concat(slots, ignore_index=True)
    keys = ["cohort", "matrix", "evidence", "method"]
    credited = slots[slots.changing].groupby(keys).parent.nunique()
    computed = credited.reindex(pd.MultiIndex.from_frame(scores[keys]), fill_value=0).to_numpy()
    if not (scores.distinct_changes == computed).all():
        raise ValueError("Shortlist counts differ from the selected slots")
    previous = pd.read_csv(REFERENCE / "earlier_shortlists.csv")
    counts = scores.merge(previous, on=keys, how="left", validate="one_to_one")
    counts["difference"] = counts.distinct_changes - counts.earlier_count
    counts.to_csv(result / "comparison.csv", index=False)
    window = output / "dialysate_window" / "measured"
    pd.read_csv(window / "features.csv").to_csv(result / "example_features.csv.gz", index=False)
    shutil.copyfile(window / "samples.csv", result / "example_samples.csv")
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
