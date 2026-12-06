import numpy as np
import pandas as pd
import pytest

from vimms.Chemicals import ChemicalMixtureFromPeakTable
from vimms.Common import NEGATIVE, POSITIVE
from vimms.Environment import Environment
from vimms.MeasuredMatrix import MeasuredMatrix


@pytest.mark.parametrize("polarity", [POSITIVE, NEGATIVE])
def test_file_round_trip(tmp_path, polarity):
    matrix = MeasuredMatrix(
        [0.2, 1.03, 4.9],
        [([150.1], [100]), ([], []), ([180.2, 193.3], [222, 50])],
        [(50, 200), (70, 300), (80, 400)],
        polarity,
    )
    path = tmp_path / "replay.mzML"
    Environment.from_measured_matrix(matrix, output=path).run()
    replay = MeasuredMatrix.read(path)
    assert replay.polarity == polarity
    np.testing.assert_allclose(replay.times, matrix.times, atol=1e-12)
    np.testing.assert_array_equal(replay.windows, matrix.windows)
    for source, dest in zip(matrix.spectra, replay.spectra, strict=True):
        np.testing.assert_allclose(dest[0], source[0])
        np.testing.assert_allclose(dest[1], source[1])


def test_mixing_uses_intensity_weighted_mass():
    matrix = MeasuredMatrix([0.5], [([145, 200], [100, 20])])
    mz, counts = matrix.mix(0, [145.00029, 215], [50, 60], 5)
    np.testing.assert_allclose(mz, [(145 * 100 + 145.00029 * 50) / 150, 200, 215], atol=1e-10)
    np.testing.assert_array_equal(counts, [150, 20, 60])


def test_reconstruction_after_sampling(tmp_path):
    times = np.arange(21, dtype=float)
    signal = np.exp2(-(((times - 10) / 2) ** 2)) * 100
    matrix = MeasuredMatrix(times, [([150, 220], [10 + y, 5 + y]) for y in signal])
    table = pd.DataFrame(dict(mz=[150, 220], rt=[10, 10], rtmin=4, rtmax=16))
    fit = ChemicalMixtureFromPeakTable.from_xcms(table, matrix=matrix, shape="local")
    assert len(fit.sample(1, ms_levels=2)[0].children) > 0
    injection = fit.reconstructed_injection()
    assert len(injection.chemicals) == 2 and all(c.children is None for c in injection.chemicals)
    env = Environment.from_measured_matrix(injection)
    env.run()
    for scan, (mz, counts) in zip(env.controller.scans[1], matrix.spectra, strict=True):
        np.testing.assert_allclose(scan.mzs, mz)
        np.testing.assert_allclose(scan.intensities, counts, rtol=1e-6)


def test_unresolved_observations_stay_in_residual():
    times = np.arange(12)
    matrix = MeasuredMatrix(times, [([100], [10])] * len(times))
    picks = pd.DataFrame(dict(mz=[100, 100.0002], rt=6, rtmin=1, rtmax=10))
    fit = ChemicalMixtureFromPeakTable.from_xcms(picks, matrix=matrix)
    assert fit.provenance.status.tolist() == ["overlap", "overlap"]
    assert fit.sample() == []
    assert fit.residual.spectra[0][1][0] == 10
