import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from psims.mzml.writer import MzMLWriter

import vimms
from vimms.Column import CleanColumn, LinearColumn
from vimms.Controller.noise import ThresholdEstimator, IncreaseEstimator
from vimms.MassSpecUtils import adduct_transformation
from vimms.Utils import decimal_to_string
from vimms.mass_spec_utils.data_import.mzmine import PickedBox, map_boxes_to_scans
from vimms.mass_spec_utils.data_import.mzml import MZMLFile
from vimms.mass_spec_utils.data_processing.mzmine import find_spectral_groups
from vimms.scripts.openms_optimise_params import ParametersBuilder, TopNParameters

remove_lines_path = Path(vimms.__file__).resolve().parent / "scripts" / "remove_lines.py"


class FakeChem:
    def __init__(self, rt, apex):
        self.rt = rt
        self._apex = apex

    def get_apex_rt(self):
        return self._apex


class FakeROI:
    def __init__(self, intensities, apex):
        self.intensity_list = intensities
        self._apex = apex

    def estimate_apex(self):
        return self._apex


def test_clean_column_no_noise():
    chems = [FakeChem(i, i) for i in range(3)]
    col = CleanColumn(chems)
    new = col.get_dataset()
    assert [c.rt for c in new] == [0, 1, 2]


def test_linear_column_fixed_offsets():
    chems = [FakeChem(0, a) for a in (0, 1, 2)]
    lc = LinearColumn.from_fixed_offsets(chems, 0.0, 1.0, 2.0)
    # offsets = intercept + linear * apex_rt
    expected = [1.0 + 2.0 * a for a in (0, 1, 2)]
    assert np.allclose(lc.offsets, expected)


def test_linear_column_drift_fn():
    roi = FakeROI([1, 2, 3], 10)
    lc = LinearColumn.from_fixed_offsets([FakeChem(0, 0)], 0.0, 1.0, 1.0)
    drift, extra = lc.drift_fn(roi, 0)
    assert drift == pytest.approx(10 - (10 - 1.0) / 2)
    assert extra == {}


def test_threshold_and_increase_estimators():
    roi = FakeROI([0, 5, 6, 7], 0)
    t = ThresholdEstimator(intensity_threshold=5, count_threshold=2)
    assert t.estimate_noise(roi) == 1.0
    i = IncreaseEstimator(count_threshold=2)
    assert i.estimate_noise(roi) == 1.0


def test_parameters_builder_set_and_error():
    pb = ParametersBuilder(TopNParameters)
    pb.set("N", 20)
    params = pb.build()
    assert params.N == 20
    with pytest.raises(ValueError):
        pb.set("NOT_REAL", 1)


def test_remove_lines_script(tmp_path, monkeypatch):
    f = tmp_path / "file.txt"
    f.write_text("a\nb\nc\nd\ne\nf\n")
    monkeypatch.setattr(sys, "argv", ["remove_lines.py", str(f)])
    runpy.run_path(remove_lines_path, run_name="__main__")
    assert f.read_text().splitlines() == ["d", "f"]


def test_decimal_to_string_and_adduct_transformation():
    assert decimal_to_string(4.5) == "4"
    assert decimal_to_string(4.567, 2) == "4.57"
    assert adduct_transformation(100.0, 1.0, 2.0) == 102.0


def _write_ms2_spectra(path, precursors_and_fragments):
    with MzMLWriter(str(path)) as writer:
        writer.controlled_vocabularies()
        writer.file_description(["MSn spectrum"], [])
        writer.software_list([{"id": "ViMMS", "version": "1"}])
        writer.instrument_configuration_list([{"id": "sim", "component_list": []}])
        writer.data_processing_list([{"id": "sim"}])
        with writer.run(id="test"), writer.spectrum_list(count=len(precursors_and_fragments)):
            for index, (precursor_mz, fragment_mz) in enumerate(precursors_and_fragments):
                writer.write_spectrum(
                    [fragment_mz],
                    [1.0],
                    id=f"scan={index + 1}",
                    params=[{"ms level": 2}, "MSn spectrum"],
                    precursor_information=(
                        {"mz": precursor_mz, "activation": ["CID"]}
                        if precursor_mz is not None
                        else None
                    ),
                    scan_start_time=float(index),
                )


def test_mzml_missing_ms2_precursors(tmp_path):
    path = tmp_path / "scans.mzML"
    _write_ms2_spectra(path, [(None, 50.0), (100.0, 50.0), (None, 50.0)])
    mzml = MZMLFile(str(path))
    assert [scan.precursor_mz for scan in mzml.scans] == [None, 100.0, None]
    box = PickedBox(1, 100, 1, 99, 101, 0, 3)
    box.find_ms2_scans(mzml)
    assert box.ms2_scans == [mzml.scans[1]]
    scans_to_boxes, boxes_to_scans = map_boxes_to_scans(mzml, [box])
    assert scans_to_boxes == {mzml.scans[1]: [box]}
    assert boxes_to_scans == {box: [mzml.scans[1]]}


def test_spectral_group_uses_highest_score(tmp_path, monkeypatch):
    pytest.importorskip("pyopenms", exc_type=ModuleNotFoundError)

    class Cluster:
        def __init__(self, spectrum, _cluster_id):
            self.spectra = [spectrum]

        @property
        def n_spectra(self):
            return len(self.spectra)

        def add_spectrum(self, spectrum):
            self.spectra.append(spectrum)

    def make_spectrum(peaks, *_args, **_kwargs):
        return list(peaks)

    def score_match(spectrum, cluster, _tolerance, _min_matches):
        return float(spectrum == cluster.spectra[0]), []

    monkeypatch.setitem(
        sys.modules, "mnet", SimpleNamespace(Spectrum=make_spectrum, Cluster=Cluster)
    )
    monkeypatch.setitem(sys.modules, "scoring_functions", SimpleNamespace(fast_cosine=score_match))
    path = tmp_path / "scans.mzML"
    _write_ms2_spectra(path, [(100.0, 50.0), (100.0, 70.0), (100.0, 50.0)])

    clusters = find_spectral_groups(str(path))[100.0]
    assert [cluster.n_spectra for cluster in clusters] == [2, 1]
