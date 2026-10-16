import numpy as np
import pytest
from sklearn.base import clone

from afcd_audit.models import MISSING_STRATEGIES, build_model
from afcd_audit.preprocess import ObservedVarianceFilter, log1p_nonneg, missing_mask


def test_filter_drops_constant_and_single_observation_columns():
    X = np.array([[1.0, 5.0, np.nan, 2.0], [2.0, 5.0, np.nan, 4.0], [3.0, 5.0, 7.0, np.nan]])
    f = ObservedVarianceFilter().fit(X)
    assert f.keep_.tolist() == [True, False, False, True]
    assert f.transform(X).shape == (3, 2)


def test_filter_is_fitted_on_training_data_only():
    train = np.array([[1.0, 4.0], [2.0, 4.0], [3.0, 4.0]])
    test = np.array([[1.0, 9.0], [2.0, 8.0]])
    f = ObservedVarianceFilter().fit(train)
    assert f.transform(test).shape == (2, 1)


def test_filter_names_follow_dataframe_columns(dataset):
    f = ObservedVarianceFilter().fit(dataset.X)
    names = f.get_feature_names_out()
    assert len(names) == f.keep_.sum()


def test_log1p_and_mask_keep_nan_semantics():
    x = np.array([[0.0, np.nan], [9.0, 3.0]])
    assert np.isnan(log1p_nonneg(x)[0, 1])
    assert missing_mask(x).tolist() == [[0.0, 1.0], [0.0, 0.0]]


@pytest.mark.parametrize("name", ["majority", "logreg", "knn", "dt", "rf", "rf_bal", "et", "hgb"])
@pytest.mark.parametrize("missing", ["zero", "zero_mask", "mask_only"])
def test_every_model_fits_and_returns_valid_probabilities(dataset, name, missing):
    y = dataset.y.astype("category").cat.codes.to_numpy()
    model = build_model(name, missing, seed=0, n_jobs=1).fit(dataset.X, y)
    proba = model.predict_proba(dataset.X)
    assert proba.shape == (len(y), len(np.unique(y)))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.isfinite(proba).all()


@pytest.mark.parametrize("name", ["dt", "rf", "hgb"])
def test_native_nan_models_accept_missing_values(dataset, name):
    y = dataset.y.astype("category").cat.codes.to_numpy()
    model = build_model(name, "native", seed=0, n_jobs=1).fit(dataset.X, y)
    assert np.isfinite(model.predict_proba(dataset.X)).all()


def test_native_strategy_rejected_for_models_without_nan_support():
    with pytest.raises(ValueError, match="cannot handle NaN"):
        build_model("logreg", "native")


def test_unknown_inputs_are_rejected():
    with pytest.raises(ValueError):
        build_model("rf", "median")
    with pytest.raises(ValueError):
        build_model("svm")


def test_scaling_statistics_come_from_the_training_fold(dataset):
    y = dataset.y.astype("category").cat.codes.to_numpy()
    model = build_model("logreg", "zero")
    model.fit(dataset.X.iloc[:60], y[:60])
    mean_before = model.named_steps["scale"].mean_.copy()
    model.predict_proba(dataset.X.iloc[60:])
    assert np.array_equal(model.named_steps["scale"].mean_, mean_before)


def test_pipelines_are_clonable_for_cross_validation():
    clone(build_model("rf", "zero_mask"))


def test_missing_strategies_are_documented_constants():
    assert set(MISSING_STRATEGIES) == {"zero", "zero_mask", "native", "mask_only"}
