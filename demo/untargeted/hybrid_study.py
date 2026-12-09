"""Reproduce the paired measured, reconstructed and peaks-only MS1 shortlist experiment."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory

from loguru import logger
import numpy as np
import pandas as pd

from vimms.Environment import Environment
from vimms.MeasuredMatrix import MeasuredMatrix
from .panel import PANEL
from .hybrid_design import DESIGNS, fit_donor, panel, draw_spikes, private_truth
from .hybrid_inputs import IMAGE, inputs, run_r, study_files
from .hybrid_fidelity import fidelity
from .hybrid_report import collect
from .shortlist import apple_evidence, assign_targets, rank_features


def acquisitions(matrix, fit, spikes, resolution_ppm=5):
    """The same spike chemicals and acquisition times are used in all three arms."""
    yield "measured", Environment.from_measured_matrix(
        matrix, spikes, resolution_ppm=resolution_ppm
    )
    yield "reconstructed", Environment.from_measured_matrix(
        fit.reconstructed_injection(), spikes, resolution_ppm=resolution_ppm
    )
    yield "peaks_only", Environment.from_measured_matrix(
        matrix.empty(), fit.sample() + spikes, resolution_ppm=resolution_ppm
    )


def cohort(design, sources, bounds, out):
    """Prepare each donor once and calibrate spike shapes only on the training donors."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(
        json.dumps(dict(**asdict(design), holdout=sources[-1].name, image=IMAGE), indent=2) + "\n"
    )
    rng = np.random.default_rng(design.seed)
    with TemporaryDirectory(dir=out) as scratch:
        scratch = Path(scratch)
        training = []
        ranges = []
        for i, source in enumerate(sources):
            matrix, table, fit = fit_donor(source, bounds / f"{source.stem}.csv", design)
            if i < len(sources) - 1:
                training.append(fit.provenance.query("status=='fitted'"))
                ranges.append(matrix.times[[0, -1]])
            with (scratch / f"{i}.p").open("wb") as stream:
                pickle.dump((matrix, fit), stream, protocol=5)
        settings = panel(np.median(ranges, axis=0), pd.concat(training), design, rng)
        pd.DataFrame(
            dict(
                parent=[p[0] for p in PANEL],
                apex=settings[0],
                left_hwhm=settings[1][:, 0],
                right_hwhm=settings[1][:, 1],
                height=settings[2],
            )
        ).to_csv(out / "panel.csv", index=False)
        del matrix, table, fit
        samples, truth = [], []
        order = rng.permutation(2 * len(sources)) + 1
        for i, source in enumerate(sources):
            with (scratch / f"{i}.p").open("rb") as stream:
                matrix, fit = pickle.load(stream)
            donor_jitter = rng.normal(0, 0.35, len(PANEL))
            for j, condition in enumerate(["control", "case"]):
                sample = f"injection_{order[2*i+j]:02d}"
                spikes, ions = draw_spikes(settings, design, condition, donor_jitter, rng)
                truth.append(
                    private_truth(matrix, ions, design.ppm, spikes).assign(sample_id=sample)
                )
                samples.append(
                    dict(
                        sample_id=sample,
                        file=f"{sample}.mzML",
                        condition=condition,
                        donor=source.stem,
                    )
                )
                for mode, env in acquisitions(matrix, fit, spikes, design.ppm):
                    directory = out / mode
                    directory.mkdir(exist_ok=True)
                    env.out_file = directory / f"{sample}.mzML"
                    env.run()
                del env
            del matrix, fit
    samples = pd.DataFrame(samples).sort_values("sample_id")
    for mode in ("measured", "reconstructed", "peaks_only"):
        samples.drop(columns="donor").to_csv(out / mode / "samples.csv", index=False)
    samples.to_csv(out / "design_samples.csv", index=False)
    pd.concat(truth).to_csv(out / "truth.csv.gz", index=False)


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


def analyse_cohort(out, design, data):
    truth = pd.read_csv(out / "truth.csv.gz")
    for mode in ("measured", "reconstructed", "peaks_only"):
        directory = out / mode
        if design.alignment == "recorded":
            # Record whether sparse spectra align under the original method in this recreation.
            try:
                run_r(
                    "analyse",
                    directory / "samples.csv",
                    directory / "obiwarp.csv",
                    design.matrix,
                    data,
                    "obiwarp",
                    design.step,
                )
            except subprocess.CalledProcessError as exc:
                if exc.returncode != 42:
                    raise
                (directory / "obiwarp.csv").unlink(missing_ok=True)
                (directory / "alignment_failure.txt").write_text(
                    (directory / "obiwarp.log").read_text()
                )
            else:
                (directory / "alignment_failure.txt").unlink(missing_ok=True)
        run_r(
            "analyse",
            directory / "samples.csv",
            directory / "features.csv",
            design.matrix,
            data,
            design.alignment,
            design.step,
        )
        score_digital_acquisition(directory, design.ppm, truth)


def apple(data, out):
    raw_markers = out / "apple_markers.csv"
    run_r("markers", data / "SpikePos.RData", raw_markers, "apple", data)
    markers = pd.read_csv(raw_markers)
    missing = {"comp", "mz", "rt"} - set(markers.columns)
    if missing:
        raise ValueError(f"Published apple marker table is missing columns: {sorted(missing)}")
    markers = markers.rename(columns={"comp": "parent"})
    standards = [MeasuredMatrix.read(p) for p in study_files(data, "mix_std*_pos.CDF")]
    markers = apple_evidence(markers, standards)
    markers.to_csv(out / "apple_standard_evidence.csv", index=False)
    for group in (1, 2, 3):
        directory = out / f"apple_real_{group}"
        directory.mkdir(exist_ok=True)
        rows = []
        for kind, cond in [("control", "control"), (f"group{group}", "case")]:
            for path in study_files(data, f"apple_{kind}_pos_*.CDF"):
                rows.append(dict(sample_id=path.stem, file=str(path), condition=cond))
        samples = pd.DataFrame(rows)
        samples.to_csv(directory / "samples.csv", index=False)
        run_r(
            "analyse",
            directory / "samples.csv",
            directory / "features.csv",
            "apple",
            data,
            "obiwarp",
            ".6",
        )
        score_apple_contrast(directory, markers)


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


def run(data, out, fetch=False):
    data, out = data.resolve(), out.resolve()
    inputs(data, fetch)
    out.mkdir(parents=True, exist_ok=False)
    bounds = out / "bounds"
    sources = {
        "dialysate": study_files(data, "*nospike*.mzXML"),
        "apple": study_files(data, "apple_control_pos_*.CDF"),
    }
    for profile, paths in sources.items():
        for path in paths:
            run_r("bounds", path, bounds / f"{path.stem}.csv", profile, data)
    fidelity(sources["dialysate"][-1], bounds, out / "fidelity", DESIGNS[0])
    for design in DESIGNS:
        directory = out / design.name
        cohort(design, sources[design.matrix], bounds, directory)
        analyse_cohort(directory, design, data)
    apple(data, out)
    collect(out, DESIGNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--preset", choices=["reference"], default="reference")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    logger.disable("vimms")
    run(args.data_dir, args.output_dir, args.fetch)


if __name__ == "__main__":
    main()
