import csv
from pathlib import Path

import numpy as np
import pymzml
import pytest

import vimms.MzmlWriter as mzml_writer_module
from vimms.Chemicals import Adducts, Isotopes, KnownChemical, MSN
from vimms.Chromatograms import ConstantChromatogram
from vimms.Common import Formula, NEGATIVE, POSITIVE
from vimms.Controller import TopNController
from vimms.Environment import Environment
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.MzmlWriter import MzmlWriter
from vimms.Utils import write_msp


class _ContextManager:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class _FakePsimsMzMLWriter:
    opened_handles = []

    def __init__(self, out_handle):
        self.opened_handles.append(out_handle)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def controlled_vocabularies(self):
        pass

    def file_description(self, *args, **kwargs):
        pass

    def sample_list(self, *args, **kwargs):
        pass

    def software_list(self, *args, **kwargs):
        pass

    def scan_settings_list(self, *args, **kwargs):
        pass

    def instrument_configuration_list(self, *args, **kwargs):
        pass

    def data_processing_list(self, *args, **kwargs):
        pass

    def run(self, *args, **kwargs):
        return _ContextManager()

    def spectrum_list(self, *args, **kwargs):
        return _ContextManager()

    def chromatogram_list(self, *args, **kwargs):
        return _ContextManager()

    def write_chromatogram(self, *args, **kwargs):
        pass

    def close(self):
        pass


def test_mzml_writer_closes_output_handle(monkeypatch, tmp_path):
    _FakePsimsMzMLWriter.opened_handles = []
    monkeypatch.setattr(mzml_writer_module, "PsimsMzMLWriter", _FakePsimsMzMLWriter)

    MzmlWriter("test_analysis", {1: []}).write_mzML(tmp_path / "test.mzML")

    assert len(_FakePsimsMzMLWriter.opened_handles) == 1
    assert _FakePsimsMzMLWriter.opened_handles[0].closed


def test_simulated_glucose_mzml_round_trip(tmp_path):
    formula = Formula("C6H12O6")
    glucose = KnownChemical(
        formula,
        Isotopes(formula),
        Adducts(formula, adduct_prior_dict={POSITIVE: {"M+H": 1, "M+Na": 1}}),
        rt=0,
        max_intensity=1e6,
        chromatogram=ConstantChromatogram(),
    )
    glucose.children = [MSN(90, 2, 1, 0.5, parent=glucose)]
    mass_spec = IndependentMassSpectrometer(POSITIVE, [glucose])
    controller = TopNController(
        POSITIVE, N=2, isolation_width=0.7, mz_tol=10, rt_tol=15, min_ms1_intensity=1e5
    )
    env = Environment(mass_spec, controller, 1, 3, progress_bar=False)
    env.run()
    env.write_mzML(tmp_path, "glucose.mzML")

    with (Path(__file__).parent / "fixtures" / "glucose_ions.csv").open() as data:
        ions = list(csv.DictReader(data))
    expected_precursors = [float(ion["monoisotopic_mz"]) for ion in ions]
    expected_isotopes = [float(ion["c13_mz"]) for ion in ions]
    selected = []
    parent = None
    with pymzml.run.Reader(str(tmp_path / "glucose.mzML")) as run:
        for spectrum in run:
            if spectrum.ms_level == 1:
                parent = spectrum
                for mz in expected_precursors + expected_isotopes:
                    assert np.any(np.isclose(parent.mz, mz, atol=1e-4, rtol=0))
            elif spectrum.ms_level == 2:
                (precursor,) = spectrum.selected_precursors
                assert parent is not None
                assert precursor["element"].get("spectrumRef") == parent.element.get("id")
                assert np.any(np.isclose(parent.mz, precursor["mz"], atol=1e-4, rtol=0))
                selected.append(precursor["mz"])
    assert sorted(selected) == pytest.approx(expected_precursors, abs=1e-4, rel=0)


def test_chloride_isotope_envelope_and_ms2_parent_in_mzml(tmp_path):
    formula = Formula("C6H12O6")
    chem = KnownChemical(
        formula,
        Isotopes(formula),
        Adducts(formula, adduct_prior_dict={NEGATIVE: {"M-H": 1, "M+Cl": 1}}),
        rt=0,
        max_intensity=1e6,
        chromatogram=ConstantChromatogram(),
    )
    chem.children = [MSN(90, 2, 1, 0.5, parent=chem)]
    ms = IndependentMassSpectrometer(NEGATIVE, [chem])
    controller = TopNController(NEGATIVE, 3, 0.006, 10, 15, 1000)
    env = Environment(ms, controller, 1, 3, progress_bar=False)
    env.run()
    env.write_mzML(tmp_path, "chloride.mzML")

    light_mz, heavy_mz = 215.03278938, 217.02983929
    heavy_scan_ids = set()
    with pymzml.run.Reader(str(tmp_path / "chloride.mzML")) as run:
        for scan in run:
            if scan.ms_level == 1:
                mzs, intensities = scan.peaks("raw").T
                (light,) = intensities[np.isclose(mzs, light_mz, rtol=0, atol=1e-5)]
                (heavy,) = intensities[np.isclose(mzs, heavy_mz, rtol=0, atol=1e-5)]
                assert heavy / light == pytest.approx(0.2424 / 0.7576)
                assert np.any(np.isclose(mzs, 179.056112, rtol=0, atol=1e-5))
            elif scan.selected_precursors[0]["mz"] == pytest.approx(heavy_mz, abs=1e-5):
                heavy_scan_ids.add(int(scan.element.get("id").split("=")[-1]))
                assert scan.mz == pytest.approx([126.966451], abs=1e-5)
    assert heavy_scan_ids
    (heavy_event,) = [
        event for event in ms.fragmentation_events if event.scan_id in heavy_scan_ids
    ]
    assert list(heavy_event.parent_adduct) == [1]
    isotope_idx = int(heavy_event.parent_isotope[0])
    assert chem.get_isotopes_for_adduct("M+Cl")[isotope_idx][2] == "M+2"

    write_msp([chem], "chloride.msp", out_dir=tmp_path, all_isotopes=True, ion_mode=[NEGATIVE])
    records = (tmp_path / "chloride.msp").read_text().strip().split("\n\n")
    (heavy_record,) = [
        record
        for record in records
        if "PRECURSORMZ: 217.03\n" in record and "126.96645 " in record
    ]
    assert "PRECURSORTYPE: [M+Cl]-" in heavy_record
    assert "IONMODE: Negative" in heavy_record
