"""Generate the six-injection positive-mode LC–MS benchmark."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from vimms.Common import POSITIVE, get_adduct_terms
from vimms.Controller import TopNController
from vimms.Environment import Environment
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.MeasuredMatrix import MeasuredMatrix
from .panel import PANEL, benchmark_chemical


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.out, args.seed)
