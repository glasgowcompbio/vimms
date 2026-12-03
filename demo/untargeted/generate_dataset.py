"""Prepare a simulated dataset design for untargeted pipeline testing.

This module creates chemicals and an experimental design consisting of two
groups (case and control). It provides utilities to generate mzML files
for each sample using a simple Top-1 DDA controller and produces a ground
truth table of the underlying peaks.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from vimms.Common import POSITIVE, PROTON_MASS, ScanParameters
from vimms.Controller import TopNController
from vimms.Environment import Environment
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.ColumnDrift import SimulatedDriftModel

from .generate_chemicals import generate_chemicals
import pandas as pd


@dataclass
class ExperimentalDesign:
    """Simple container describing sample groups."""

    samples: Dict[str, List[str]]


@dataclass
class Dataset:
    """Container describing input data for the pipeline."""

    design: ExperimentalDesign
    mzml_files: Dict[str, Path]
    ground_truth: Optional[pd.DataFrame] = None
    mgf_file: Optional[Path] = None


class AcquiredSamples(dict):
    """Chemical lists keyed by sample, with the MS1 times at which each chemical appeared."""

    def __init__(self):
        super().__init__()
        self.ms1_times = {}


def create_design(n_samples_per_group: int = 5) -> ExperimentalDesign:
    """Return an experimental design with case and control groups."""

    design = {
        "case": [f"case_{i + 1}" for i in range(n_samples_per_group)],
        "control": [f"control_{i + 1}" for i in range(n_samples_per_group)],
    }
    return ExperimentalDesign(samples=design)


def setup_simulation(
    n_chemicals=100, n_samples_per_group=5
):
    """Generate chemicals and an experimental design."""

    chemicals = generate_chemicals(n_chemicals)
    design = create_design(n_samples_per_group)
    return chemicals, design


def _protonated_mz(chem, rt):
    offset = chem.chromatogram.get_relative_mz(rt - chem.rt)
    return chem.isotopes[0][0] + PROTON_MASS + offset


def _observed_ms1_times(events):
    times = defaultdict(list)
    for event in events:
        if event.ms_level != 1:
            continue
        # Another isotope or adduct can produce an event when M+H lies outside the scan.
        mz = _protonated_mz(event.chem, event.query_rt)
        params = event.scan_params
        if params.get(ScanParameters.FIRST_MASS) <= mz <= params.get(ScanParameters.LAST_MASS):
            times[event.chem].append(event.query_rt)
    return times


def generate_mzml_files(
    chemicals: list,
    design: ExperimentalDesign,
    out_dir: Path,
    max_rt: int = 180,
    top_n: int = 1,
    column_params=None,
) -> AcquiredSamples:
    """Generate an mzML file for each sample in ``design``.

    Parameters
    ----------
    chemicals:
        List of simulated chemicals.
    design:
        Experimental design describing the sample groups.
    out_dir:
        Directory where the mzML files will be written.
    max_rt:
        Maximum retention time (seconds) for the simulation.
    top_n:
        Number of precursors to fragment in each cycle.
    column_params:
        Optional parameters for ``SimulatedDriftModel`` specifying
        ``noise_sd``, ``intercept_params``, ``linear_params`` and ``random_state``.

    Returns
    -------
    AcquiredSamples
        Chemical lists and recorded MS1 times for constructing observable ground truth.
    """

    drift = None
    if column_params is not None:
        intercept_mu, intercept_sd = column_params.get("intercept_params", (0.0, 5.0))
        slope_offset, slope_sd = column_params.get("linear_params", (0.0, 0.001))
        drift = SimulatedDriftModel(
            intercept_mu=intercept_mu, intercept_sd=intercept_sd,
            slope_mu=1.0 + slope_offset, slope_sd=slope_sd,
            noise_sd=column_params.get("noise_sd", 0.1),
            random_state=column_params.get("random_state"),
        )

    sample_chems = AcquiredSamples()
    for group, samples in design.samples.items():
        group_dir = out_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            sample_data = chemicals
            if drift is not None:
                sample_data = drift.make_column(chemicals).get_dataset()
            ms = IndependentMassSpectrometer(POSITIVE, sample_data)
            controller = TopNController(
                POSITIVE, top_n, 1, 10, 15, 1000
            )
            env = Environment(
                ms,
                controller,
                0,
                max_rt,
                progress_bar=False,
                out_dir=group_dir,
                out_file=f"{sample}.mzML",
            )
            env.run()
            sample_chems[sample] = sample_data
            sample_chems.ms1_times[sample] = _observed_ms1_times(ms.fragmentation_events)
    return sample_chems


def generate_ground_truth_table(chemicals, design, per_sample_chems=None):
    """Describe protonated monoisotopic peaks for each sample.

    With the sample mapping from ``generate_mzml_files``, report the observed peak bounds
    and the strongest sampled point. Without acquisition data, report theoretical peaks.
    """
    columns = ["sample", "compound_id", "mz_apex", "rt_apex", "intensity",
               "mz_min", "mz_max", "rt_min", "rt_max"]
    records = []
    observed = isinstance(per_sample_chems, AcquiredSamples)
    for samples in design.samples.values():
        for sample in samples:
            sample_data = chemicals if per_sample_chems is None else per_sample_chems[sample]
            for compound_id, chem in enumerate(sample_data):
                protonated = dict(chem.adducts.get(POSITIVE, [])).get("M+H", 0)
                abundance = chem.isotopes[0][1]
                if not protonated or not abundance:
                    continue
                chrom = chem.chromatogram
                if not observed:
                    rt_min, rt_max, apex = chem.get_min_rt(), chem.get_max_rt(), chem.get_apex_rt()
                else:
                    times = per_sample_chems.ms1_times[sample].get(chem, [])
                    if not times:
                        continue
                    rt_min, rt_max = min(times), max(times)
                    apex = max(times, key=lambda rt: chrom.get_relative_intensity(rt - chem.rt))
                offset = apex - chem.rt
                mz = _protonated_mz(chem, apex)
                intensity = chem.max_intensity * protonated * abundance
                intensity *= chrom.get_relative_intensity(offset)
                records.append((sample, compound_id, mz, apex, intensity,
                                mz - 0.01, mz + 0.01, rt_min, rt_max))
    return pd.DataFrame.from_records(records, columns=columns)


def write_ground_truth_mgf(chemicals: list, out_file: Path) -> None:
    """Write apex reference spectra for monoisotopic protonated precursors."""

    ms = IndependentMassSpectrometer(POSITIVE, chemicals)

    with open(out_file, "w") as f:
        for compound_id, chem in enumerate(chemicals):
            if not chem.children:
                continue
            adduct_names = [name for name, _ in chem.adducts.get(POSITIVE, [])]
            if "M+H" not in adduct_names:
                continue
            adduct = adduct_names.index("M+H")
            rt_apex = chem.get_apex_rt()
            pepmass = _protonated_mz(chem, rt_apex)

            f.write("BEGIN IONS\n")
            f.write(f"TITLE=compound_{compound_id}\n")
            f.write(f"PEPMASS={pepmass:.5f}\n")
            f.write("CHARGE=1+\n")
            f.write(f"RTINSECONDS={rt_apex:.2f}\n")
            precursor_intensity = ms._get_intensity_ms1(chem, rt_apex, 0, adduct)
            for frag in chem.children:
                mz = ms.get_ms2_peaks_from_chemical(frag, 0, adduct)
                intensity = ms._get_intensity_ms2(frag, precursor_intensity)
                f.write(f"{mz:.5f} {intensity:.1f}\n")
            f.write("END IONS\n")


def generate_synthetic_dataset(
    out_dir: Path,
    n_chemicals: int = 100,
    n_samples_per_group: int = 5,
    max_rt: int = 180,
    top_n: int = 1,
    use_rt_noise: bool = False,
    noise_sd: float = 0.1,
    intercept_params: tuple[float, float] = (0.0, 5.0),
    linear_params: tuple[float, float] = (0.0, 0.001),
    drift_seed: int | None = None,
) -> Dataset:
    """Generate a synthetic dataset and return a :class:`Dataset` object."""

    out_dir.mkdir(parents=True, exist_ok=True)
    chemicals, design = setup_simulation(n_chemicals, n_samples_per_group)

    column_params = None
    if use_rt_noise:
        column_params = {
            "noise_sd": noise_sd,
            "intercept_params": intercept_params,
            "linear_params": linear_params,
            "random_state": drift_seed,
        }

    sample_chems = generate_mzml_files(
        chemicals,
        design,
        out_dir,
        max_rt=max_rt,
        top_n=top_n,
        column_params=column_params,
    )

    gt = generate_ground_truth_table(
        chemicals,
        design,
        per_sample_chems=sample_chems,
    )
    gt_file = out_dir / "ground_truth.csv"
    gt.to_csv(gt_file, index=False)
    mgf_file = out_dir / "ground_truth.mgf"
    write_ground_truth_mgf(chemicals, mgf_file)

    mzml_files = {
        sample: out_dir / group / f"{sample}.mzML"
        for group, samples in design.samples.items()
        for sample in samples
    }
    return Dataset(design=design, mzml_files=mzml_files, ground_truth=gt, mgf_file=mgf_file)
