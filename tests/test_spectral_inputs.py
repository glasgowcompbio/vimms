from vimms.ChemicalSamplers import MGFMS2Sampler
from vimms.mass_spec_utils.adduct_calculator.adduct_rules import AdductTransformer
from vimms.mass_spec_utils.data_processing.alignment import Peak, PeakSet
from vimms.mass_spec_utils.library_matching import hmdb
from vimms.mass_spec_utils.library_matching.spec_libraries import HMDBLibrary
from vimms.mass_spec_utils.library_matching.spectrum import Spectrum


def test_mgf_precursor_mass_and_intensity(tmp_path):
    path = tmp_path / "spectra.mgf"
    path.write_text(
        "BEGIN IONS\nSPECTRUMID=a\nPEPMASS=500.2 12345\n90 10\nEND IONS\n"
        "BEGIN IONS\nSPECTRUMID=b\nPEPMASS=601.3\t7000\n80 5\nEND IONS\n"
    )
    spectra = MGFMS2Sampler(path).spectra_dict
    assert [spectra[key].precursor_mz for key in ("a", "b")] == [500.2, 601.3]


def test_adduct_rules_belong_to_each_transformer(tmp_path):
    tables = []
    for name, mass in [("[M+H]+", 1), ("[M+Na]+", 23)]:
        folder = tmp_path / str(mass)
        folder.mkdir()
        (folder / "ions.txt").write_text(f"name,charge,c,d,mass,scale\n{name},1,0,0,{mass},1\n")
        tables.append(AdductTransformer(folder))
    assert tables[0].adduct_list() == ["[M+H]+"]
    assert tables[1].adduct_list() == ["[M+Na]+"]


def test_hmdb_library_polarity_and_transformations(tmp_path, monkeypatch):
    rules = tmp_path / "rules.txt"
    rules.write_text(
        "name,charge,c,d,mass,scale\n[M+H]+,1,0,0,1,1\n[M-H]-,-1,0,0,-1,1\n"
        "[M+Cl]-,-1,0,0,35,1\n"
    )
    monkeypatch.setattr(hmdb, "AdductTransformer", lambda: AdductTransformer(tmp_path))
    csv_path = tmp_path / "compounds.csv"
    csv_path.write_text("HMDB1,C10\n")
    for mode in ["positive", "negative"]:
        (tmp_path / f"{mode}.xml").write_text(
            f"<spectrum><database-id>HMDB1</database-id><id>{mode}</id>"
            f"<ionization-mode>{mode}</ionization-mode><ms-ms-peaks><peak>"
            "<mass-charge>90</mass-charge><intensity>5</intensity></peak></ms-ms-peaks></spectrum>"
        )
    positive = HMDBLibrary(csv_path, tmp_path)
    negative = HMDBLibrary(csv_path, tmp_path, mode="negative", transformations=["[M+Cl]-"])
    both = HMDBLibrary(csv_path, tmp_path, mode="both")
    assert [r.precursor_mz for r in positive.sorted_record_list] == [121]
    assert set(positive.records) == {"positive:HMDB1:[M+H]+"}
    assert set(negative.records) == {"negative:HMDB1:[M+Cl]-"}
    assert negative.sorted_record_list[0].precursor_mz == 155
    assert set(both.records) == {"positive:HMDB1:[M+H]+", "negative:HMDB1:[M-H]-"}


def test_representative_ms2_has_highest_total_intensity():
    first = Peak(100, 1, 100, "sample1", 1)
    first.add_ms2_spectrum(Spectrum(100, [(60, 30), (70, 30)]))
    second = Peak(100, 1, 100, "sample2", 2)
    second.add_ms2_spectrum(Spectrum(100, [(70, 50)]))
    aligned = PeakSet(first)
    aligned.add_peak(second)
    assert aligned.get_ms2() is first.ms2_spectrum


def test_unknown_match_kept_in_report_and_omitted_from_scores(tmp_path):
    from vimms.Common import save_obj
    from vimms.mass_spec_utils.library_matching.spectrum import SpectralRecord
    from vimms.scripts.DDA_vs_DIA import matched_spectra_as_df

    folder = tmp_path / "topN"
    folder.mkdir()
    precursor = Spectrum(100, [(50, 1)])
    hits = [
        SpectralRecord(100, [(50, 1)], {"names": [name], "dot_product": 0.8}, "test", name)
        for name in ["Unknown", "glucose"]
    ]
    save_obj({precursor: hits}, folder / "matched_spectra.p")
    matches, scores = matched_spectra_as_df(tmp_path, ["topN"])
    assert matches["names"].isna().tolist() == [True, False]
    assert scores["name"].tolist() == ["glucose"]
