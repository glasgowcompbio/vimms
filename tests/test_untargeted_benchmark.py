from pathlib import Path

import numpy as np
import pandas as pd
import pymzml
import pytest

from demo.untargeted.generate import generate
from demo.untargeted.score import evaluate, score


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("benchmark") / "fixture")


def test_reproducible_acquisition_and_ion_trace_truth(dataset, tmp_path):
    other = generate(tmp_path / "repeat")
    for name in ["inputs/samples.csv", "truth/compounds.csv", "truth/ions.csv"]:
        assert (dataset / name).read_bytes() == (other / name).read_bytes()
    truth = pd.read_csv(dataset / "truth/ions.csv")
    for file in sorted((dataset / "inputs").glob("*.mzML")):
        with pymzml.run.Reader(str(file)) as a, pymzml.run.Reader(
            str(other / "inputs" / file.name)
        ) as b:
            ms1 = []
            for scan, repeat in zip(a, b, strict=True):
                assert scan.ms_level == repeat.ms_level
                assert scan.scan_time == repeat.scan_time
                np.testing.assert_array_equal(scan.peaks("raw"), repeat.peaks("raw"))
                if scan.ms_level == 1:
                    ms1.append((scan.scan_time_in_minutes() * 60, scan.peaks("raw")))
        sample = truth[truth.sample_id == file.stem]
        for row in sample[sample.compound_id.isin(["C01", "C12"])].itertuples():
            trace = [
                (rt, peaks[np.isclose(peaks[:, 0], row.mz, rtol=0, atol=1e-7), 1].sum())
                for rt, peaks in ms1
            ]
            if row.status == "absent":
                assert max(y for _, y in trace) == 0
                continue
            signal = [(t, y) for t, y in trace if y > 0]
            t, y = np.array(signal).T
            assert t[y.argmax()] == pytest.approx(row.rt_seconds)
            assert y.max() == pytest.approx(row.height)
            assert np.trapezoid(y, t) == pytest.approx(row.area)


def test_scoring_deliberate_errors(dataset):
    truth = pd.read_csv(dataset / "truth/ions.csv")
    obs = truth[truth.status == "observed"].copy()
    export = obs.rename(columns={"ion_id": "feature_id", "compound_id": "compound_group_id"})
    columns = ["sample_id", "feature_id", "mz", "rt_seconds", "area", "compound_group_id"]
    export = export[columns].copy()
    perfect, _, baseline = evaluate(truth, export)
    assert perfect["detection_recall"] == perfect["alignment"]["recall"] == 1
    assert perfect["ion_grouping"]["precision"] == perfect["ion_grouping"]["recall"] == 1
    assert baseline.set_index("compound_id").loc["C01", "measured_ratio"] > 1.8
    annotated = export.assign(compound_id="pipeline annotation", condition="blind", status="found")
    assert evaluate(truth, annotated)[0] == perfect

    dropped = export.iloc[0]
    damaged = export.drop(dropped.name).copy()
    split = damaged.index[damaged.feature_id == "C03:M+H:0"][0]
    damaged.loc[split, "feature_id"] = "split"
    damaged.loc[damaged.compound_group_id == "C06", "compound_group_id"] = "C03"
    case_ids = truth.loc[truth.condition == "case", "sample_id"].unique()
    reverse = damaged.sample_id.isin(case_ids) & damaged.feature_id.eq("C01:M+H:0")
    damaged.loc[reverse, "area"] /= 4
    missing = truth[truth.status == "absent"].iloc[0]
    damaged.loc[len(truth)] = [
        missing.sample_id,
        "spurious",
        missing.mz,
        missing.rt_seconds,
        10,
        "z",
    ]

    result, rows, ratios = evaluate(truth, damaged)
    assert result["missed"] == result["extra"] == result["detections_at_designed_absence"] == 1
    assert result["alignment"]["split_pairs"] > 0 and result["ion_grouping"]["merged_pairs"] > 0
    assert rows.loc[rows.result == "missed", "ion_id"].item() == dropped.feature_id
    assert rows.loc[rows.result == "detected_at_absence", "feature_id"].item() == "spurious"
    assert rows.loc[rows.feature_id == "split", "ion_id"].item() == "C03:M+H:0"
    assert ratios.set_index("compound_id").loc["C01", "measured_ratio"] < 0.6

    empty, _, _ = evaluate(truth, export.iloc[:0].drop(columns="compound_group_id"))
    assert empty["ion_grouping"] is None and empty["detection_recall"] == 0
    with pytest.raises(ValueError, match="one nonempty feature ID"):
        evaluate(truth, pd.concat([export, export.iloc[:1]]))


def test_shipped_export_and_reports(dataset, tmp_path):
    reference = Path(__file__).resolve().parents[1] / "demo/untargeted/reference/features.csv"
    summary, matches, ratios = score(dataset / "truth", reference, tmp_path)
    assert summary["detected"] == len(pd.read_csv(reference)) == 762
    assert summary["missed"] == summary["extra"] == 0
    assert summary["alignment"]["recall"] == summary["alignment"]["precision"] == 1
    # Check fine structure individually, even where multiple components fall
    # inside the default 10 ppm scoring window.
    observed = matches[matches.status == "observed"]
    np.testing.assert_allclose(observed.mz_reported, observed.mz_true, rtol=1e-7, atol=0)
    pair = observed[observed.compound_id.isin(["C03", "C06"])]
    assert pair.groupby(["sample_id", "compound_group_id"]).compound_id.nunique().max() == 1
    assert ratios.set_index("compound_id").loc["C12", "case_n"] == 0
    for name in ["summary.json", "matches.csv", "quantification.csv"]:
        assert (tmp_path / name).stat().st_size > 0
