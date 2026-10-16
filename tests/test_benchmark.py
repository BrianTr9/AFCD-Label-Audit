import json

import pandas as pd
from conftest import write_workbook

from afcd_audit.benchmark import Config, md_table, run_all


def test_run_all_writes_every_artifact_and_is_reproducible(tmp_path, raw):
    xlsx = write_workbook(raw, tmp_path / "afcd.xlsx")
    configs = [
        Config("majority-class", "majority"),
        Config("Logistic regression", "logreg"),
        Config("Random forest (native NaN)", "rf", "native", {"n_jobs": 1}),
    ]
    kwargs = dict(
        n_repeats=1, n_splits=4, n_boot=30, noise_seeds=1, configs=configs, log=lambda _: None
    )

    res = run_all(xlsx, tmp_path / "a", **kwargs)
    again = run_all(xlsx, tmp_path / "b", **kwargs)

    out = tmp_path / "a"
    for name in (
        "benchmark.csv",
        "per_class.csv",
        "review_queue.csv",
        "selective_prediction.csv",
        "noise_detection_raw.csv",
        "slices_by_derivation.csv",
        "results.json",
        "RESULTS.md",
    ):
        assert (out / name).exists(), name
    for fig in (
        "benchmark_macro_f1",
        "per_class_recall",
        "risk_coverage",
        "reliability",
        "noise_detection",
        "confusion_subcategory",
    ):
        assert (out / "figures" / f"{fig}.png").stat().st_size > 0, fig

    assert res["primary_model"]["name"] != "majority-class"
    assert res["dataset"]["n_groups"] == 4 and res["dataset"]["out_of_scope_groups"] == ["99"]
    assert res["single_split_baseline"]["n_test"] > 0
    assert json.loads((out / "results.json").read_text())["protocol"]["n_splits"] == 4

    bench_a = pd.read_csv(out / "benchmark.csv")
    bench_b = pd.read_csv(tmp_path / "b" / "benchmark.csv")
    pd.testing.assert_frame_equal(bench_a, bench_b)
    assert res["benchmark"] == again["benchmark"]


def test_md_table_formats_floats_and_keeps_text():
    table = md_table(pd.DataFrame({"a": ["x"], "b": [0.123456]}), ".2f")
    assert table.splitlines() == ["| a | b |", "|---|---|", "| x | 0.12 |"]
