
from demo.untargeted.generate_chemicals import generate_chemicals
from demo.untargeted.generate_dataset import (
    create_design,
    generate_mzml_files,
    generate_ground_truth_table,
    write_ground_truth_mgf,
    setup_simulation,
    generate_synthetic_dataset,
)

from demo.untargeted.join_aligner import join_align
from demo.untargeted.evaluation import compute_group_metrics
from demo.untargeted.peak_picking import peak_table_from_ground_truth
from demo.untargeted.pipeline import run_pipeline
import pandas as pd


def test_generate_chemicals_length():
    chems = generate_chemicals(10)
    assert len(chems) == 10
    # ensure each chemical has expected attributes
    for chem in chems:
        assert hasattr(chem, 'mass')
        assert hasattr(chem, 'rt')


def test_create_design():
    design = create_design(3)
    assert design.samples['case'] == ['case_1', 'case_2', 'case_3']
    assert len(design.samples['control']) == 3


def test_setup_simulation_returns_data():
    chems, design = setup_simulation(20, 2)
    assert len(chems) == 20
    assert len(design.samples['case']) == 2


def test_generate_mzml_files(tmp_path):
    chems, design = setup_simulation(3, 1)
    generate_mzml_files(chems, design, tmp_path, max_rt=20, top_n=1)
    assert (tmp_path / 'case' / 'case_1.mzML').is_file()


def test_generate_ground_truth_table():
    chems, design = setup_simulation(2, 1)
    df = generate_ground_truth_table(chems, design)
    assert {'sample', 'compound_id', 'mz_min', 'mz_max'} <= set(df.columns)
    assert len(df) == 4  # 2 samples (case/control) * 2 chemicals


def test_write_ground_truth_mgf(tmp_path):
    chems = generate_chemicals(2)
    out_file = tmp_path / "lib.mgf"
    write_ground_truth_mgf(chems, out_file)
    text = out_file.read_text()
    assert text.startswith("BEGIN IONS")


def test_join_align_groups_by_tolerances():
    peaks = pd.DataFrame(
        {
            "sample": ["s1", "s1", "s2", "s3"],
            "mz": [100.0, 105.0, 100.01, 200.0],
            "rt": [1.0, 1.5, 1.01, 2.0],
            "intensity": [10, 5, 20, 30],
        }
    )
    aligned = join_align(peaks, mz_tol=0.02, rt_tol=0.05)
    assert set(aligned.columns) == {"s1", "s2", "s3"}
    assert len(aligned) == 3
    assert aligned.loc[0, "s1"] == 10
    assert aligned.loc[0, "s2"] == 20
    assert aligned.loc[1, "s1"] == 5
    assert aligned.loc[2, "s3"] == 30


def test_join_align_handles_missing_samples():
    peaks = pd.DataFrame(
        {
            "sample": ["s1", "s2"],
            "mz": [50.0, 50.01],
            "rt": [0.5, 0.49],
            "intensity": [5, 15],
        }
    )
    aligned = join_align(peaks, mz_tol=0.02, rt_tol=0.02)
    assert len(aligned) == 1
    assert aligned.loc[0, "s1"] == 5
    assert aligned.loc[0, "s2"] == 15


def test_compute_group_metrics_perfect():
    df = pd.DataFrame({
        "group": [0, 0, 1, 1],
        "compound_id": [1, 1, 2, 2],
    })
    metrics = compute_group_metrics(df)
    assert metrics["f1"] == 1.0
    assert metrics["ari"] == 1.0


def test_compute_group_metrics_imperfect():
    df = pd.DataFrame({
        "group": [0, 0, 1, 1],
        "compound_id": [1, 2, 1, 2],
    })
    metrics = compute_group_metrics(df)
    assert 0 <= metrics["precision"] < 1.0


def test_peak_table_from_ground_truth():
    gt = pd.DataFrame(
        {
            "sample": ["s1", "s2"],
            "compound_id": [0, 1],
            "mz_apex": [100.0, 200.0],
            "rt_apex": [1.0, 2.0],
            "intensity": [10, 20],
            "mz_min": [99.9, 199.9],
            "mz_max": [100.1, 200.1],
            "rt_min": [0.9, 1.9],
            "rt_max": [1.1, 2.1],
        }
    )
    peaks = peak_table_from_ground_truth(gt)
    assert set(peaks.columns) == {"sample", "mz", "rt", "intensity"}
    assert len(peaks) == 2
    assert peaks.loc[1, "rt"] == 2.0


def test_run_pipeline(tmp_path):
    dataset = generate_synthetic_dataset(
        tmp_path,
        n_chemicals=1,
        n_samples_per_group=1,
        max_rt=20,
        top_n=1,
    )
    metrics = run_pipeline(dataset, tmp_path, mz_tol=0.02, rt_tol=0.1)
    assert set(metrics) == {"precision", "recall", "f1", "ari"}
    assert (tmp_path / "aligned.csv").is_file()


def test_reference_fragments_and_observable_truth(tmp_path, monkeypatch):
    import pymzml
    import pytest
    from demo.untargeted import generate_dataset as generator
    from vimms.Chemicals import MSN, UnknownChemical
    from vimms.Chromatograms import ConstantChromatogram

    seen = UnknownChemical(180, 0, 100000, ConstantChromatogram())
    seen.children = [MSN(90, 2, 1, 0.5, parent=seen)]
    late = UnknownChemical(220, 60, 100000, ConstantChromatogram())
    light = UnknownChemical(68, 0, 10000, ConstantChromatogram(), children=[])
    light.isotopes = [(68, 0.5, "Mono"), (70, 0.5, "M+2")]
    design = create_design(1)
    monkeypatch.setattr(generator, "setup_simulation", lambda *_: ([late, seen, light], design))
    dataset = generate_synthetic_dataset(tmp_path, max_rt=2)
    assert dataset.ground_truth["compound_id"].tolist() == [1, 1]
    assert dataset.ground_truth["rt_max"].between(0, 2).all()
    mass, intensity = map(float, dataset.mgf_file.read_text().splitlines()[-2].split())
    for file in dataset.mzml_files.values():
        with pymzml.run.Reader(str(file)) as reader:
            fragment = next(scan for scan in reader if scan.ms_level == 2).peaks("raw")[0]
        assert mass == pytest.approx(fragment[0], abs=0.00001)
        assert intensity == pytest.approx(fragment[1])
    assert intensity == 50000
    assert run_pipeline(dataset, tmp_path)["f1"] == 1

    monkeypatch.setattr(generator, "setup_simulation", lambda *_: ([late], design))
    empty = generate_synthetic_dataset(tmp_path / "empty", max_rt=2)
    assert empty.ground_truth.empty
    metrics = run_pipeline(empty, tmp_path / "empty")
    assert set(metrics.values()) == {0}
    empty_table = pd.read_csv(tmp_path / "empty" / "aligned.csv")
    assert empty_table.empty and set(empty_table) == {"case_1", "control_1"}


def test_join_align_keeps_competing_peaks_and_uses_closest_match():
    peaks = pd.DataFrame(
        [("A", 100, 5, 10), ("A", 100.005, 5, 80), ("B", 100.004, 5.02, 50)],
        columns=["sample", "mz", "rt", "intensity"],
    )
    matrix, labels = join_align(peaks, 0.01, 0.5, return_labels=True)
    assert not labels.duplicated(["sample", "group"]).any()
    assert list(matrix.itertuples(index=False, name=None)) == [(10, 0), (80, 50)]


def test_statistics_tolerate_measurement_error_and_count_missed_links():
    import pytest
    from demo.untargeted.generate_dataset import Dataset
    from demo.untargeted.processing import compute_statistics

    gt = pd.DataFrame(
        [("A", 4, 100, 5, 100), ("B", 4, 100, 5, 100), ("C", 4, 100, 5, 100)],
        columns=["sample", "compound_id", "mz_apex", "rt_apex", "intensity"],
    )
    dataset = Dataset(create_design(1), {}, gt)
    measured = pd.DataFrame(
        [("A", 100.001, 5.02, 101, 0), ("B", 99.999, 4.99, 85, 0)],
        columns=["sample", "mz", "rt", "intensity", "group"],
    )
    result = compute_statistics(measured, dataset)
    assert result["precision"] == 1
    assert result["recall"] == pytest.approx(1 / 3)

    # A peak just outside tolerance in C makes two spurious links in group 0.
    measured.loc[2] = ["C", 100.02, 5, 100, 0]
    assert compute_statistics(measured, dataset)["precision"] == pytest.approx(1 / 3)
    assert compute_statistics(measured, dataset, mz_tol=0.03)["f1"] == 1


def test_pipeline_writes_normalized_and_imputed_intensities(tmp_path):
    from demo.untargeted.generate_dataset import Dataset
    from demo.untargeted.pipeline import SyntheticPipeline

    class ProcessedPipeline(SyntheticPipeline):
        def normalize(self, aligned):
            return aligned / 2

        def impute(self, normalized):
            return normalized.mask(normalized == 0, 7)

    gt = pd.DataFrame(
        [("case_1", 42, 200, 5, 100)],
        columns=["sample", "compound_id", "mz_apex", "rt_apex", "intensity"],
    )
    ProcessedPipeline(Dataset(create_design(1), {}, gt), tmp_path).run()
    saved = pd.read_csv(tmp_path / "aligned.csv")
    assert saved.to_dict("records") == [{"case_1": 50.0, "control_1": 7.0}]


def test_seeded_drift_repeats_between_models_and_varies_between_injections():
    import numpy as np
    from vimms.Chemicals import UnknownChemical
    from vimms.Chromatograms import ConstantChromatogram
    from vimms.ColumnDrift import SimulatedDriftModel

    chems = [UnknownChemical(100, rt, 100, ConstantChromatogram()) for rt in (1, 5, 10)]

    def injections():
        model = SimulatedDriftModel(intercept_sd=2, slope_sd=0.1, noise_sd=1, random_state=42)
        return [model.make_column(chems).offsets for _ in range(2)]

    first, second = injections()
    np.testing.assert_array_equal(injections(), [first, second])
    assert not np.array_equal(first, second)
