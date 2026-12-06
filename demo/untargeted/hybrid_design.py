"""Reference cohorts, spike calibration and private parent truth for the paired study."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vimms.Chemicals import ChemicalMixtureFromPeakTable
from vimms.Chromatograms import SplitGaussianChromatogram
from vimms.Common import POSITIVE, get_adduct_terms
from vimms.MeasuredMatrix import MeasuredMatrix
from .generate import PANEL, benchmark_chemical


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


DESIGNS = (
    Design("dialysate_full", "dialysate", step=".6"),
    Design("dialysate_window", "dialysate", (560, 640)),
    Design("apple_window", "apple", (385, 470), alignment="recorded"),
    Design("apple_coelution", "apple", (385, 470), 102, 0.5, 0, False),
)


def fit_donor(path, bounds, design, shape="split_gaussian"):
    matrix = MeasuredMatrix.read(path)
    table = pd.read_csv(bounds)
    if design.window:
        matrix = matrix.window(*design.window)
        table = table[table.rtmin.ge(matrix.times[0]) & table.rtmax.le(matrix.times[-1])]
    fit = ChemicalMixtureFromPeakTable.from_xcms(table, matrix=matrix, ppm=design.ppm, shape=shape)
    return matrix, table, fit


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
    for r in truth.sort_values("mz").itertuples():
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
    for row in rows:
        m, t, h = row["mz"], row["rt"], row["height"]
        chem = parents[row["parent"]]
        lo, hi = matrix.times.searchsorted(chem.get_min_rt()), matrix.times.searchsorted(
            chem.get_max_rt(), "right"
        )
        rt = matrix.times[lo:hi]
        chrom = chem.chromatogram
        signal = h * np.interp(rt - chem.rt, chrom.rts, chrom.intensities, left=0, right=0)
        if len(rt):
            row["rt"] = t = rt[signal.argmax()]
            row["height"] = h = signal.max()
        row["area"] = np.trapezoid(signal, rt) if len(rt) else 0.0
        gate = m * ppm * 1e-6
        overlap = any(
            other["parent"] != row["parent"]
            and abs(other["mz"] - m) <= gate
            and abs(other["rt"] - t) <= 4
            for other in rows
        )
        for i in range(
            matrix.times.searchsorted(t - 3), matrix.times.searchsorted(t + 3, "right")
        ):
            masses, y = matrix.spectra[i]
            if (
                y[masses.searchsorted(m - gate): masses.searchsorted(m + gate, "right")].sum()
                >= 0.1 * h
            ):
                overlap = True
                break
        row["ambiguous"] = overlap
    return pd.DataFrame(rows)
