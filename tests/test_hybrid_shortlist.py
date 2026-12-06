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
