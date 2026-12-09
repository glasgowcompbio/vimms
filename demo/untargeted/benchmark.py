"""Generate a six-injection LC–MS benchmark and score a pipeline feature export."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from vimms.Chemicals import Isotopes, KnownChemical, MSN
from vimms.Chromatograms import FunctionalChromatogram
from vimms.Common import Formula, POSITIVE, get_adduct_terms
from vimms.Controller import TopNController
from vimms.Environment import Environment
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.MeasuredMatrix import MeasuredMatrix

KEYS = ["sample_id", "feature_id"]
COORDS = ["mz", "rt_seconds"]
GROUP = "compound_group_id"

# Synthetic analytes. Formulas determine masses, not structural identifications.
# ID, formula, reference apex (seconds), designed case/control ratio.
PANEL = [
    ("C01", "C6H12O6", 16, 2),
    ("C02", "C9H11NO2", 34, 2),
    ("C03", "C14H18N2O5", 54, 2),
    ("C04", "C10H14N2", 45, 0.5),
    ("C05", "C12H22O11", 78, 0.5),
    ("C06", "C8H10N4O2", 54, 1),
    ("C07", "C6H8O7", 25, 1),
    ("C08", "C8H9NO2", 67, 1),
    ("C09", "C16H32O2", 90, 1),
    ("C10", "C9H8O4", 84, 1),
    ("C11", "C11H12N2O2", 100, 1),
    ("C12", "C5H11NO2", 111, 0),
]


def benchmark_chemical(formula, apex, height):
    formula = Formula(formula)
    isotopes = Isotopes(formula)
    chrom = FunctionalChromatogram("normal", [0, 2.4])
    chem = KnownChemical(
        formula,
        isotopes,
        None,
        apex - chrom.get_apex_rt(),
        height,
        chrom,
        include_adducts_isotopes=False,
    )
    chem.isotopes = isotopes.get_isotopes(0.99)
    chem.adducts = {POSITIVE: [("M+H", 1.0), ("M+Na", 0.32)]}
    chem.children = [MSN(chem.mass * 0.6, 2, 1.0, 0.4, parent=chem)]
    return chem


def _observations(matrix, sample, group, chemicals):
    rows = []
    for (compound, _, _, ratio), chem in zip(PANEL, chemicals, strict=True):
        present = group == "control" or ratio > 0
        span = slice(
            matrix.times.searchsorted(chem.get_min_rt()),
            matrix.times.searchsorted(chem.get_max_rt(), side="right"),
        )
        rt = matrix.times[span]
        for adduct, _ in chem.adducts[POSITIVE]:
            scale, shift = get_adduct_terms(adduct)
            for i, (mass, _, isotope) in enumerate(chem.get_isotopes_for_adduct(adduct)):
                mz = mass * scale + shift
                intensity = matrix.ion_trace(mz, 0.001, span)
                observed = present and intensity.any()
                rows.append(
                    dict(
                        sample_id=sample,
                        condition=group,
                        compound_id=compound,
                        ion_id=f"{compound}:{adduct}:{i}",
                        adduct=adduct,
                        isotope=isotope,
                        status=(
                            "absent" if not present else "observed" if observed else "unobserved"
                        ),
                        mz=mz,
                        rt_seconds=rt[intensity.argmax()] if observed else chem.get_apex_rt(),
                        height=intensity.max() if observed else 0,
                        area=np.trapezoid(intensity, rt) if observed else 0,
                        designed_ratio=ratio,
                    )
                )
    return rows


def _write(root, seed):
    rng = np.random.default_rng(seed)
    inputs, truth = root / "inputs", root / "truth"
    inputs.mkdir()
    truth.mkdir()
    samples, observations = [], []
    groups = rng.permutation(["case"] * 3 + ["control"] * 3)
    for order, group in enumerate(groups, 1):
        sample = f"injection_{order:02d}"
        drift = rng.normal(0, 0.6)
        chemicals, present = [], []
        for _, formula, rt, ratio in PANEL:
            factor = ratio if group == "case" else 1
            chem = benchmark_chemical(
                formula, rt + drift + rng.normal(0, 0.08), 1e6 * factor * rng.lognormal(0, 0.035)
            )
            chemicals.append(chem)
            if factor:
                present.append(chem)
        filename = f"{sample}.mzML"
        instrument = IndependentMassSpectrometer(POSITIVE, present)
        controller = TopNController(POSITIVE, 1, 1, 10, 15, 1000)
        Environment(
            instrument, controller, 0, 125, progress_bar=False, out_dir=inputs, out_file=filename
        ).run()
        samples.append((sample, filename, group, order))
        matrix = MeasuredMatrix.read(inputs / filename)
        observations.extend(_observations(matrix, sample, group, chemicals))
    pd.DataFrame(samples, columns=["sample_id", "file", "condition", "injection_order"]).to_csv(
        inputs / "samples.csv", index=False
    )
    pd.DataFrame(
        PANEL, columns=["compound_id", "formula", "reference_rt_seconds", "designed_ratio"]
    ).to_csv(truth / "compounds.csv", index=False)
    pd.DataFrame(observations).to_csv(truth / "ions.csv", index=False)


def generate(out, seed=42):
    """Write inputs and held-back truth together into a new directory."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "benchmark"
        root.mkdir()
        _write(root, seed)
        root.rename(out)
    return out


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("generate", help="Generate acquisitions and held-back truth")
    create.add_argument("out", type=Path)
    create.add_argument("--seed", type=int, default=42)
    evaluate_export = commands.add_parser("score", help="Score a long-form feature export")
    evaluate_export.add_argument("truth", type=Path)
    evaluate_export.add_argument("export", type=Path)
    evaluate_export.add_argument("out", type=Path)
    evaluate_export.add_argument("--ppm", type=float, default=10)
    evaluate_export.add_argument("--rt-seconds", type=float, default=3)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.out, args.seed)
    else:
        summary, _, _ = score(args.truth, args.export, args.out, args.ppm, args.rt_seconds)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
