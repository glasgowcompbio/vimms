"""Check unspiked replay by reading the mzML written by the native acquisition path."""

import json

import numpy as np
import pandas as pd

from vimms.Environment import Environment
from vimms.MeasuredMatrix import MeasuredMatrix
from .hybrid_design import fit_donor


def trace(matrix, mass, ppm):
    lo, hi = mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)
    return np.array(
        [y[m.searchsorted(lo): m.searchsorted(hi, "right")].sum() for m, y in matrix.spectra]
    )


def fidelity(source, bounds, out, design):
    out.mkdir(parents=True, exist_ok=True)
    matrix, table, smooth = fit_donor(source, bounds / f"{source.stem}.csv", design)
    _, _, local = fit_donor(source, bounds / f"{source.stem}.csv", design, shape="local")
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
    }
    (out / "scan_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    props = smooth.provenance.query("status=='fitted'")
    feature_id = props.loc[
        (props.relative_rmse - props.relative_rmse.median()).abs().idxmin(), "feature_id"
    ]
    pick = table.set_index("feature_id").loc[feature_id]
    df = pd.DataFrame(
        {
            "rt": matrix.times,
            "measured": trace(replay, pick.mz, design.ppm),
            "residual": trace(smooth.residual, pick.mz, design.ppm),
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
        df[shape] = trace(recon, pick.mz, design.ppm)
        records = []
        for r in regions.itertuples():
            lo, hi = matrix.times.searchsorted(r.rtmin), matrix.times.searchsorted(
                r.rtmax, "right"
            )
            times = matrix.times[lo:hi]
            if len(times) < 2:
                continue
            # Match the written matrix and reconstruction at the same m/z and integration bounds.
            low, high = r.mz * (1 - design.ppm * 1e-6), r.mz * (1 + design.ppm * 1e-6)

            def interval(src):
                return np.array(
                    [
                        y[m.searchsorted(low): m.searchsorted(high, "right")].sum()
                        for m, y in src.spectra[lo:hi]
                    ]
                )

            measured, recreated = interval(matrix), interval(recon)
            area = np.trapezoid(measured, times)
            if area > 0:
                records.append(
                    dict(
                        feature_id=r.feature_id,
                        model=shape,
                        area_ratio=np.trapezoid(recreated, times) / area,
                        height_ratio=recreated.max() / measured.max(),
                        apex_shift_seconds=times[recreated.argmax()] - times[measured.argmax()],
                        normalized_rmse=np.sqrt(np.mean((recreated - measured) ** 2))
                        / measured.max(),
                    )
                )
        pd.DataFrame(records).to_csv(out / f"{shape}_fidelity.csv.gz", index=False)
    df.to_csv(out / "chromatogram.csv.gz", index=False)
    smooth.provenance.to_csv(out / "assignments.csv.gz", index=False)
