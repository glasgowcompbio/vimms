"""Collect the compact notebook inputs and compare against the reported aggregate counts."""

import json
import shutil

import pandas as pd

from .hybrid_inputs import REFERENCE


def collect(output, designs):
    result = output / "report"
    result.mkdir(exist_ok=True)
    scores, slots, manifests = [], [], {}
    for design in designs:
        root = output / design.name
        manifests[design.name] = json.loads((root / "design.json").read_text())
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
    slots.to_csv(result / "slots.csv.gz", index=False)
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
