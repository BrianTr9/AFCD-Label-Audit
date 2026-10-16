import numpy as np
import pandas as pd

from afcd_audit.cli import main
from afcd_audit.model_io import align_features, load_model, suggest
from afcd_audit.models import build_model


def test_align_features_normalises_names_and_fills_absent_columns_with_nan():
    df = pd.DataFrame({"Protein \n(g)": [1.0], "Unknown (g)": [2.0]})
    out, unknown = align_features(df, ["Protein (g)", "Fat (g)"])
    assert out.columns.tolist() == ["Protein (g)", "Fat (g)"]
    assert out["Protein (g)"].iloc[0] == 1.0 and np.isnan(out["Fat (g)"].iloc[0])
    assert unknown == ["Unknown (g)"]


def test_train_then_predict_round_trip(tmp_path, raw, capsys):
    xlsx = tmp_path / "afcd.xlsx"
    with pd.ExcelWriter(xlsx) as writer:
        pd.DataFrame([[None] * len(raw.columns)] * 2).to_excel(
            writer, sheet_name="All solids & liquids per 100 g", header=False, index=False
        )
        raw.to_excel(writer, sheet_name="All solids & liquids per 100 g", startrow=2, index=False)

    model_path = tmp_path / "m.joblib"
    assert (
        main(
            [
                "train",
                "--data",
                str(xlsx),
                "--model",
                "Random forest (native NaN)",
                "--out",
                str(model_path),
            ]
        )
        == 0
    )
    artifact = load_model(model_path)
    assert artifact["meta"]["n_train"] > 0
    assert "review_threshold" in artifact["meta"]

    sample = raw.iloc[:5].drop(columns=["Public Food Key", "Classification", "Derivation"])
    csv = tmp_path / "in.csv"
    sample.to_csv(csv, index=False)
    out_csv = tmp_path / "out.csv"
    assert (
        main(["predict", "--model", str(model_path), "--input", str(csv), "--output", str(out_csv)])
        == 0
    )
    result = pd.read_csv(out_csv)
    assert len(result) == 5
    assert {"Food Name", "suggestion_1", "probability_1", "needs_review"} <= set(result.columns)
    assert result["probability_1"].between(0, 1).all()


def test_unknown_model_name_is_a_clean_error(tmp_path, raw):
    assert main(["train", "--data", str(tmp_path / "x.xlsx"), "--model", "nope"]) == 2


def test_suggest_marks_low_confidence_rows_for_review(dataset):
    y = dataset.y.astype("category").cat.codes.to_numpy()
    classes = sorted(dataset.y.unique())
    pipe = build_model("rf", "zero", n_jobs=1).fit(dataset.X, y)
    artifact = {
        "pipeline": pipe,
        "classes": classes,
        "feature_names": list(dataset.X.columns),
        "meta": {"review_threshold": 1.01},
    }
    assert suggest(artifact, dataset.X.head(3))["needs_review"].all()
    artifact["meta"]["review_threshold"] = 0.0
    assert not suggest(artifact, dataset.X.head(3))["needs_review"].any()
