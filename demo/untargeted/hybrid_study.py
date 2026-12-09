"""Reproduce the paired measured, reconstructed and peaks-only MS1 shortlist experiment."""

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen
import zlib

from loguru import logger
import numpy as np
import pandas as pd

from vimms.Chemicals import ChemicalMixtureFromPeakTable
from vimms.Chromatograms import SplitGaussianChromatogram
from vimms.Common import POSITIVE, get_adduct_terms
from vimms.Environment import Environment
from vimms.MeasuredMatrix import MeasuredMatrix
from vimms.PeakFitting import half_widths
from .benchmark import PANEL, benchmark_chemical
from .shortlist import apple_evidence, collect, score_apple_contrast, score_digital_acquisition

REFERENCE = Path(__file__).resolve().parent / "reference"
IMAGE = (
    "quay.io/biocontainers/bioconductor-camera@sha256:"
    "5c7178776233646d8f45895f0c31f13d3046deaa7c7bdc61fd5aa71e0ed968e2"
)


def study_files(directory, pattern):
    """Select only acquisitions named in the checked reference manifest."""
    with (REFERENCE / "hybrid_inputs.csv").open() as stream:
        paths = [directory / row["file"] for row in csv.DictReader(stream)]
    return sorted(p for p in paths if p.match(pattern))


def inputs(directory, fetch=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (REFERENCE / "hybrid_inputs.csv").open() as stream:
        for row in csv.DictReader(stream):
            path = directory / row["file"]
            if path.exists():
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]:
                        continue
                if not fetch:
                    raise ValueError(f"Input checksum differs for {path}")
            if not fetch:
                raise FileNotFoundError(
                    f"Missing {path}. Use --fetch to retrieve the reference inputs."
                )
            url = row["url"]
            headers = {}
            if row["offset"]:
                start = int(row["offset"])
                end = start + int(row["compressed_size"]) - 1
                url += f"?range={start}-{end}"
                headers["Range"] = f"bytes={start}-{end}"
            with urlopen(Request(url, headers=headers), timeout=180) as response:
                if headers and response.status != 206:
                    raise ValueError("Archive server did not return the requested member range")
                data = response.read()
            if headers:
                data = zlib.decompress(data, -15)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Downloaded checksum differs for {path}")
            with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)


def run_r(action, source, output, profile, data_dir, *settings):
    """Mount inputs read-only; expose only the study output directory for writes."""
    source, output, data_dir = (p.resolve() for p in (source, output, data_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        script = Path(tmp) / "hybrid_xcms.R"
        script.write_bytes((REFERENCE / script.name).read_bytes())
        staged = Path(tmp) / output.name
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-v",
            f"{script}:/study.R:ro",
            "-v",
            f"{data_dir}:{data_dir}:ro",
            "-v",
            f"{output.parent}:{output.parent}",
            IMAGE,
            "Rscript",
            "/study.R",
            action,
            str(source),
            str(staged),
            profile,
            *settings,
        ]
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        staged.replace(output)


@dataclass(frozen=True)
class Design:
    name: str
    matrix: str
    window: tuple | None = None
    seed: int = 101
    response: float = 2.0
    separation: float = 0.5
    variable_adduct: bool = True
    alignment: str = "obiwarp"
    step: str = ".5"

    @property
    def ppm(self):
        return 20 if self.matrix == "apple" else 5

    def fit_donor(self, path, bounds):
        """Fit the donor peaks within this design’s acquisition window."""
        matrix = MeasuredMatrix.read(path)
        table = pd.read_csv(bounds)
        if self.window:
            matrix = matrix.window(*self.window)
            table = table[table.rtmin.ge(matrix.times[0]) & table.rtmax.le(matrix.times[-1])]
        fit = ChemicalMixtureFromPeakTable.from_xcms(
            table, matrix=matrix, ppm=self.ppm, shape="split_gaussian"
        )
        return matrix, table, fit


DESIGNS = (
    Design("dialysate_full", "dialysate", step=".6"),
    Design("dialysate_window", "dialysate", (560, 640)),
    Design("apple_window", "apple", (385, 470), alignment="recorded"),
    Design("apple_coelution", "apple", (385, 470), 102, 0.5, 0, False),
)


def panel(bounds, calibration, design, rng):
    positions = np.array([r[2] for r in PANEL])
    apex = np.interp(
        positions,
        [positions.min(), positions.max()],
        bounds[0] + np.array([0.14, 0.86]) * (bounds[1] - bounds[0]),
    )
    indices = rng.integers(len(calibration), size=len(PANEL))
    widths = calibration[["fitted_left", "fitted_right"]].to_numpy()[indices]
    margin = (bounds[1] - bounds[0]) / 12
    widths = np.minimum(widths, margin / 2)
    apex[5] = apex[2] + design.separation * sum(widths[2])
    height = calibration.height.quantile([0.55, 0.9]).to_numpy()
    return apex, widths, np.resize(height, len(PANEL))


def draw_spikes(settings, design, condition, donor_jitter, rng):
    centers, widths, heights = settings
    chems, truth = [], []
    for i, (name, formula, _, ratio) in enumerate(PANEL):
        if name == "C06":
            ratio = design.response
        if name == "C12":
            ratio = 1.0
        c = benchmark_chemical(formula, centers[i], heights[i])
        c.chromatogram = SplitGaussianChromatogram(*widths[i])
        c.rt = centers[i] + donor_jitter[i] + rng.normal(0, 0.18) - c.chromatogram.get_apex_rt()
        c.max_intensity *= rng.lognormal(0, 0.16) * (ratio if condition == "case" else 1)
        sodium = 0.32 * (rng.lognormal(0, 0.35) if design.variable_adduct else 1)
        c.adducts[POSITIVE] = [("M+H", 1.0), ("M+Na", sodium)]
        chems.append(c)
        for adduct, frac in c.adducts[POSITIVE]:
            scale, shift = get_adduct_terms(adduct)
            for mass, abundance, _ in c.get_isotopes_for_adduct(adduct):
                truth.append(
                    dict(
                        parent=name,
                        changing=ratio != 1,
                        mz=mass * scale + shift,
                        rt=c.get_apex_rt(),
                        height=c.max_intensity * frac * abundance,
                    )
                )
    return chems, pd.DataFrame(truth)


def private_truth(matrix, truth, ppm, spikes):
    """Score against the independently rendered panel; flag overlapping measured signal."""
    rows = []
    for r in truth.sort_values(["parent", "mz"]).itertuples():
        if (
            rows
            and r.parent == rows[-1]["parent"]
            and abs(r.mz - rows[-1]["mz"]) <= r.mz * ppm * 1e-6
        ):
            last = rows[-1]
            last["mz"] += (r.mz - last["mz"]) * r.height / (last["height"] + r.height)
            last["height"] += r.height
        else:
            rows.append({k: getattr(r, k) for k in ["parent", "changing", "mz", "rt", "height"]})
    parents = dict(zip([p[0] for p in PANEL], spikes))
    observed = []
    for row in rows:
        chem = parents[row["parent"]]
        lo = matrix.times.searchsorted(chem.get_min_rt())
        hi = matrix.times.searchsorted(chem.get_max_rt(), "right")
        rt = matrix.times[lo:hi]
        windows = matrix.windows[lo:hi]
        chrom = chem.chromatogram
        signal = row["height"] * np.interp(
            rt - chem.rt, chrom.rts, chrom.intensities, left=0, right=0
        )
        signal[(row["mz"] < windows[:, 0]) | (row["mz"] > windows[:, 1])] = 0
        if not np.any(signal > 0):
            continue
        row.update(rt=rt[signal.argmax()], height=signal.max(), area=np.trapezoid(signal, rt))
        observed.append(row)

    # Every comparison must use the acquired apex of both ions.
    for row in observed:
        mz, rt = row["mz"], row["rt"]
        other_parent = any(
            other["parent"] != row["parent"]
            and abs(other["mz"] - mz) <= max(mz, other["mz"]) * ppm * 1e-6
            and abs(other["rt"] - rt) <= 4
            for other in observed
        )
        lo = matrix.times.searchsorted(rt - 3)
        hi = matrix.times.searchsorted(rt + 3, "right")
        background = matrix.ion_trace(mz, ppm, slice(lo, hi))
        row["ambiguous"] = other_parent or np.any(background >= 0.1 * row["height"])
    columns = ["parent", "changing", "mz", "rt", "height", "area", "ambiguous"]
    return pd.DataFrame(observed, columns=columns).sort_values("mz", ignore_index=True)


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
            matrix, table, fit = design.fit_donor(source, bounds / f"{source.stem}.csv")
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


def width(times, signal):
    baseline = np.interp(times, times[[0, -1]], signal[[0, -1]])
    widths = half_widths(times, np.maximum(signal - baseline, 0))
    return np.nan if widths is None else sum(widths)


def fidelity(source, bounds, out, design):
    out.mkdir(parents=True, exist_ok=True)
    matrix, table, smooth = design.fit_donor(source, bounds / f"{source.stem}.csv")
    local = ChemicalMixtureFromPeakTable.from_xcms(
        table, matrix=matrix, ppm=design.ppm, shape="local"
    )
    pd.testing.assert_series_equal(local.provenance.status, smooth.provenance.status)
    reference = out / "measured.mzML"
    Environment.from_measured_matrix(matrix, output=reference).run()
    replay = MeasuredMatrix.read(reference)
    np.testing.assert_allclose(replay.times, matrix.times, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(replay.windows, matrix.windows)
    for (a, b), (c, d) in zip(matrix.spectra, replay.spectra, strict=True):
        np.testing.assert_allclose(a, c, rtol=1e-9)
        np.testing.assert_allclose(b, d, rtol=1e-7)
    checks = {
        "source": source.name,
        "scans": len(matrix.times),
        "centroids": sum(len(m) for m, _ in matrix.spectra),
        "checked_times_windows_centroids": True,
        "xcms_observations": len(table),
        "fit_status_counts": smooth.provenance.status.value_counts().to_dict(),
    }
    measured_tic = np.array([y.sum(dtype=float) for _, y in matrix.spectra])
    props = smooth.provenance.query("status=='fitted'")
    feature_id = props.loc[
        (props.relative_rmse - props.relative_rmse.median()).abs().idxmin(), "feature_id"
    ]
    pick = table.set_index("feature_id").loc[feature_id]
    df = pd.DataFrame(
        {
            "rt": matrix.times,
            "measured": replay.ion_trace(pick.mz, design.ppm),
            "residual": smooth.residual.ion_trace(pick.mz, design.ppm),
            "feature_id": feature_id,
            "mz": pick.mz,
            "rtmin": pick.rtmin,
            "rtmax": pick.rtmax,
        }
    )
    regions = table.merge(props[["feature_id", "chemical_index"]], on="feature_id")
    for shape, fit in [("local", local), ("split_gaussian", smooth)]:
        path = out / f"{shape}.mzML"
        Environment.from_measured_matrix(fit.reconstructed_injection(), output=path).run()
        recon = MeasuredMatrix.read(path)
        reconstructed_tic = np.array([y.sum(dtype=float) for _, y in recon.spectra])
        checks[f"{shape}_relative_tic_error"] = (
            abs(measured_tic - reconstructed_tic).sum() / measured_tic.sum()
        )
        df[shape] = recon.ion_trace(pick.mz, design.ppm)
        records = []
        for r in regions.itertuples():
            lo, hi = matrix.times.searchsorted(r.rtmin), matrix.times.searchsorted(
                r.rtmax, "right"
            )
            times = matrix.times[lo:hi]
            if len(times) < 2:
                continue
            scans = slice(lo, hi)
            measured = matrix.ion_trace(r.mz, design.ppm, scans)
            recreated = recon.ion_trace(r.mz, design.ppm, scans)
            area = np.trapezoid(measured, times)
            if area > 0:
                records.append(
                    dict(
                        feature_id=r.feature_id,
                        model=shape,
                        area_ratio=np.trapezoid(recreated, times) / area,
                        height_ratio=recreated.max() / measured.max(),
                        width_ratio=width(times, recreated) / width(times, measured),
                        apex_shift_seconds=times[recreated.argmax()] - times[measured.argmax()],
                        normalized_rmse=np.sqrt(np.mean((recreated - measured) ** 2))
                        / measured.max(),
                    )
                )
        pd.DataFrame(records).to_csv(out / f"{shape}_fidelity.csv.gz", index=False)
    (out / "scan_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    df.to_csv(out / "chromatogram.csv.gz", index=False)
    smooth.provenance.to_csv(out / "assignments.csv.gz", index=False)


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
    collect(out, DESIGNS, REFERENCE)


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
