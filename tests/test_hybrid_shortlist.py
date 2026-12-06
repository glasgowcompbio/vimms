import pandas as pd

from demo.untargeted.shortlist import rank_features, score_slots


def test_truth_is_joined_after_selecting_a_group_representative():
    samples = pd.DataFrame(
        {"sample_id": ["a", "b", "c", "d"], "condition": ["control", "control", "case", "case"]}
    )
    features = pd.DataFrame(
        {
            "feature_id": ["F1", "F2", "F3"],
            "mz": [100.0, 200.0, 300.0],
            "rt": [10.0, 10.0, 20.0],
            "shape": [1, 1, 2],
            "abundance": [1, 2, 3],
            "a": [100, 100, 100],
            "b": [100, 100, 100],
            "c": [400, 300, 200],
            "d": [400, 300, 200],
        }
    )
    ranking = rank_features(features, samples, budget=2)
    truth = pd.DataFrame(
        dict(
            parent=["P1", "P2", "P3"],
            mz=[100.0, 200.0, 300.0],
            rt=[10, 10, 20],
            changing=True,
            ambiguous=[False, False, True],
        )
    )
    slots, scores = score_slots(ranking, truth, 5)
    assert scores.set_index("method").distinct_changes.to_dict() == {
        "individual": 2,
        "shape": 1,
        "abundance": 2,
    }
    shape = slots.loc[slots.method == "shape"]
    assert shape.feature_id.tolist() == ["F1", "F3"]
    assert pd.isna(shape.iloc[1].parent)


def test_unassigned_camera_features_each_get_a_slot():
    samples = pd.DataFrame({"sample_id": ["c", "t"], "condition": ["control", "case"]})
    features = pd.DataFrame(
        {
            "feature_id": ["A", "B"],
            "mz": [100, 200],
            "rt": [5, 6],
            "shape": [None, None],
            "abundance": [1, 1],
            "c": [10, 10],
            "t": [20, 40],
        }
    )
    ranked = rank_features(features, samples)
    assert ranked.loc[ranked.method == "shape", "feature_id"].tolist() == ["B", "A"]
    assert rank_features(features.assign(c=0, t=0), samples).empty


def test_truth_uses_both_acquired_apices_and_respects_scan_windows():
    from demo.untargeted.hybrid_design import private_truth
    from vimms.Chemicals import UnknownChemical
    from vimms.Chromatograms import SplitGaussianChromatogram
    from vimms.Common import POSITIVE
    from vimms.MeasuredMatrix import MeasuredMatrix

    recording = MeasuredMatrix([0.0, 3.0], [([], []), ([], [])], (50, 200))
    ions = pd.DataFrame(
        {
            "parent": ["C01", "C02", "C03", "C04"],
            "changing": True,
            "mz": [100, 100.0001, 300, 125],
            "rt": [0, 4.5, 0, 80],
            "height": 100,
        }
    )
    chrom = SplitGaussianChromatogram(1, 1)
    spikes = [
        UnknownChemical.from_observed_ion(
            r.mz, r.rt - chrom.get_apex_rt(), r.height, chrom, POSITIVE
        )
        for r in ions.itertuples()
    ]
    observed = private_truth(recording, ions, 5, spikes)
    assert observed.parent.tolist() == ["C01", "C02"]
    assert observed.rt.tolist() == [0, 3]
    assert observed.ambiguous.tolist() == [True, True]


def test_r_export_is_published_only_after_success(monkeypatch, tmp_path):
    import subprocess
    from pathlib import Path
    import pytest
    from demo.untargeted.hybrid_inputs import run_r

    output = tmp_path / "features.csv"
    output.write_text("previous table")

    def interrupted(command, **kwargs):
        Path(command[-2]).write_text("partial table")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        run_r("bounds", tmp_path / "source.mzML", output, "apple", tmp_path)
    assert output.read_text() == "previous table"


def test_ranking_rejects_unlabelled_or_duplicate_samples():
    import pytest

    samples = pd.DataFrame({"sample_id": ["a", "b"], "condition": ["case", "unknown"]})
    with pytest.raises(ValueError, match="explicit labels"):
        rank_features(pd.DataFrame(), samples)
    with pytest.raises(ValueError, match="sample ID"):
        rank_features(pd.DataFrame(), samples.assign(sample_id="a", condition=["case", "control"]))
