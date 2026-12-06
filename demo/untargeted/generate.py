"""Generate the six-injection positive-mode LC–MS benchmark."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pymzml

from vimms.Chemicals import Isotopes, KnownChemical, MSN
from vimms.Chromatograms import FunctionalChromatogram
from vimms.Common import Formula, POSITIVE, get_adduct_terms
from .generate_dataset import ExperimentalDesign, generate_mzml_files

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


def read_ms1(path):
    """Return (seconds, centroid array) for every recorded MS1 scan."""
    with pymzml.run.Reader(str(path)) as reader:
        return [(s.scan_time_in_minutes() * 60, s.peaks("raw")) for s in reader if s.ms_level == 1]


def ion_trace(scans, mz, start, end, ppm=0.001):
    """Sum matching centroids per MS1 scan, retaining zeros inside the time window."""
    times, intensities = [], []
    for rt, peaks in scans:
        if start <= rt <= end:
            near = abs(peaks[:, 0] - mz) <= mz * ppm * 1e-6
            times.append(rt)
            intensities.append(peaks[near, 1].sum())
    return np.asarray(times), np.asarray(intensities)


def _observations(scans, sample, group, chemicals):
    rows = []
    for (compound, _, _, ratio), chem in zip(PANEL, chemicals, strict=True):
        present = group == "control" or ratio > 0
        for adduct, _ in chem.adducts[POSITIVE]:
            scale, shift = get_adduct_terms(adduct)
            for i, (mass, _, isotope) in enumerate(chem.get_isotopes_for_adduct(adduct)):
                mz = mass * scale + shift
                rt, intensity = ion_trace(scans, mz, chem.get_min_rt(), chem.get_max_rt())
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
        design = ExperimentalDesign({"": [sample]})
        generate_mzml_files(present, design, inputs, max_rt=125)
        filename = f"{sample}.mzML"
        samples.append((sample, filename, group, order))
        observations.extend(_observations(read_ms1(inputs / filename), sample, group, chemicals))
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
