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
    (subset,) = fit.sample(1, ms_levels=2)
    assert subset.children
    subset.chromatogram.intensities[:] = 0
    subset.adducts[POSITIVE].clear()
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
    assert fit.provenance.chemical_index.isna().all()
    assert fit.sample() == []
    assert fit.residual.spectra[0][1][0] == 10


def test_empty_xcms_table_preserves_recorded_signal():
    matrix = MeasuredMatrix([1.0], [([150.0], [20.0])])
    table = pd.DataFrame(columns=["mz", "rt", "rtmin", "rtmax"])
    fit = ChemicalMixtureFromPeakTable.from_xcms(table, matrix=matrix)
    assert fit.provenance.status.empty
    env = Environment.from_measured_matrix(fit.reconstructed_injection())
    env.run()
    np.testing.assert_array_equal(env.controller.scans[1][0].intensities, [20.0])
    with pytest.raises(ValueError, match="integration bounds"):
        ChemicalMixtureFromPeakTable.from_xcms(
            pd.DataFrame([dict(mz=150.0, rt=1.0, rtmin=3.0, rtmax=0.0)]), matrix=matrix
        )


@pytest.mark.parametrize("polarity", [POSITIVE, NEGATIVE])
def test_table_ion_mass_and_split_peak_area(polarity):
    from vimms.Chromatograms import ConstantChromatogram
    from vimms.Chemicals import UnknownChemical

    table = pd.DataFrame([dict(mz=250.0, rt=15.0, into=800.0, left_hwhm=0.5, right_hwhm=2.0)])
    fit = ChemicalMixtureFromPeakTable.from_xcms(table, polarity=polarity)
    (ion,) = fit.sample()
    assert ion.get_apex_rt() == pytest.approx(15.0)
    assert ion.max_intensity * np.trapezoid(
        ion.chromatogram.intensities, ion.chromatogram.rts
    ) == pytest.approx(800.0)
    constant = UnknownChemical.from_observed_ion(
        320.0, 0.0, 200.0, ConstantChromatogram(), polarity
    )
    matrix = MeasuredMatrix([14.5, 15.0, 17.0], [([], [])] * 3, (100.0, 500.0), polarity)
    env = Environment.from_measured_matrix(matrix, [constant, ion])
    env.run()
    for scan, fraction in zip(env.controller.scans[1], [0.5, 1.0, 0.5], strict=True):
        np.testing.assert_allclose(scan.mzs, [250.0, 320.0], atol=1e-6)
        assert scan.intensities[0] == pytest.approx(fraction * ion.max_intensity)


def test_cdf_time_units_and_polarity(tmp_path):
    from scipy.io import netcdf_file

    path = tmp_path / "recording.cdf"
    with netcdf_file(path, "w") as file:
        file.test_ionization_polarity = "Negative Polarity"
        file.createDimension("scan", 2)
        file.createDimension("point", 2)
        for name, vals in [
            ("scan_acquisition_time", [1.0, 1.5]),
            ("mass_range_min", [50.0, 60.0]),
            ("mass_range_max", [500.0, 600.0]),
            ("scan_index", [0, 1]),
            ("point_count", [1, 1]),
        ]:
            kind = "i" if name in ("scan_index", "point_count") else "f"
            file.createVariable(name, kind, ("scan",))[:] = vals
        file.variables["scan_acquisition_time"].units = "minutes"
        file.createVariable("mass_values", "f", ("point",))[:] = [100.0, 120.0]
        file.createVariable("intensity_values", "i", ("point",))[:] = [40, 20]
        file.variables["intensity_values"].scale_factor = 2.0
    matrix = MeasuredMatrix.read(path)
    assert matrix.polarity == NEGATIVE
    np.testing.assert_array_equal(matrix.times, [60.0, 90.0])
    assert matrix.spectra[0][1][0] == 80
    with pytest.raises(ValueError, match="Polarity"):
        MeasuredMatrix.read(path, polarity=POSITIVE)


def test_recording_rejects_incompatible_instrument_and_scan_window():
    from vimms.Common import get_default_scan_params
    from vimms.MassSpec import IndependentMassSpectrometer

    matrix = MeasuredMatrix([1.0], [([150.0], [20.0])], (100.0, 200.0))
    with pytest.raises(ValueError, match="polarity"):
        IndependentMassSpectrometer(NEGATIVE, [], measured_matrix=matrix)
    instrument = IndependentMassSpectrometer(POSITIVE, [], measured_matrix=matrix)
    instrument.time = 1.0
    with pytest.raises(ValueError, match="schedule and windows"):
        instrument.step(params=get_default_scan_params(), call_controller=False)


def test_mixed_chromatograms_with_an_empty_polarity_batch():
    from vimms.Chemicals import UnknownChemical
    from vimms.Chromatograms import ConstantChromatogram, SplitGaussianChromatogram
    from vimms.MassSpecUtils import ChemDataCollector, generate_chem_ms1_peaks

    silent = UnknownChemical.from_observed_ion(140, 0, 100, ConstantChromatogram(), NEGATIVE)
    silent.adducts[POSITIVE] = []
    chrom = SplitGaussianChromatogram(1, 2)
    visible = UnknownChemical.from_observed_ion(160, -chrom.get_apex_rt(), 500, chrom, POSITIVE)
    for with_intensity in (True, False):
        parents, isotopes, adducts, peaks = generate_chem_ms1_peaks(
            [silent, visible, silent], 0.0, ChemDataCollector(POSITIVE), with_intensity
        )
        assert list(parents) == [visible]
        assert isotopes.dtype.kind == adducts.dtype.kind == "i"
        assert peaks.shape == (1, 5)
        assert peaks[0, 0] == pytest.approx(160)
        if with_intensity:
            assert peaks[0, 1] == pytest.approx(500)


def test_mixed_centroids_can_be_used_as_a_recording():
    matrix = MeasuredMatrix([1], [([100, 200], [0, 5])])
    mixed = matrix.mix(0, [100, 99, 150, 150], [0, 3, 0, 4], 5)
    result = matrix.with_spectra([mixed])
    np.testing.assert_array_equal(result.spectra[0][0], [99, 100, 150, 200])
    np.testing.assert_array_equal(result.ion_trace(150, 5), [4])
    with pytest.raises(ValueError, match="sorted"):
        MeasuredMatrix([1], [(np.array([200, 100], dtype=np.uint32), [1, 3])])


def test_table_defaults_fill_only_the_missing_side():
    table = pd.DataFrame([dict(mz=200, rt=10, maxo=500, left_hwhm=1)])
    fit = ChemicalMixtureFromPeakTable(table, default_widths=(3, 2), abundance="height")
    (ion,) = fit.sample()
    assert fit.provenance.assumed_widths.tolist() == [True]
    apex = ion.chromatogram.get_apex_rt()
    assert ion.chromatogram.get_relative_intensity(apex - 1) == pytest.approx(0.5)
    assert ion.chromatogram.get_relative_intensity(apex + 2) == pytest.approx(0.5)


def test_unlabelled_mzml_uses_the_supplied_polarity(tmp_path):
    from lxml import etree

    matrix = MeasuredMatrix([1], [([150], [5])], polarity=NEGATIVE)
    path = tmp_path / "scan.mzML"
    Environment.from_measured_matrix(matrix, output=path).run()
    tree = etree.parse(str(path))
    for term in tree.xpath('//*[@accession="MS:1000129"]'):
        term.getparent().remove(term)
    tree.write(str(path))
    assert MeasuredMatrix.read(path, polarity=NEGATIVE).polarity == NEGATIVE
    assert MeasuredMatrix.read(path).polarity == POSITIVE


def test_mzxml_scan_can_override_run_centroiding(tmp_path):
    pytest.importorskip("pyteomics.mzxml")
    path = tmp_path / "centroiding.mzXML"
    template = """<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">
    <msRun scanCount="1"><dataProcessing centroided="0"/>
    <scan num="1" msLevel="1" peaksCount="1" retentionTime="PT1S"
          polarity="any" startMz="50" endMz="200" {centroided}>
      <peaks precision="32" byteOrder="network" pairOrder="m/z-int">QsgAAEEgAAA=</peaks>
    </scan></msRun></mzXML>"""
    path.write_text(template.format(centroided=""))
    with pytest.raises(ValueError, match="centroid"):
        MeasuredMatrix.read(path)
    path.write_text(template.format(centroided='centroided="1"'))
    matrix = MeasuredMatrix.read(path, polarity=NEGATIVE)
    assert matrix.polarity == NEGATIVE
    np.testing.assert_allclose(matrix.spectra[0], [[100], [10]])
