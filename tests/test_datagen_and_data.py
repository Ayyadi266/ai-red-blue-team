"""Tests for the lab trace generator (datagen) and Module B data preparation."""
import numpy as np

from redblue import datagen as dg


def test_schema_and_labels(small_config):
    df = dg.generate_dataset(small_config)
    for col in dg.FEATURE_COLUMNS + [dg.LABEL_COLUMN, dg.CATEGORY_COLUMN, "flow_id", "ts"]:
        assert col in df.columns
    # label is consistent with the scenario tag
    assert (df["label"] == (df["attack_cat"] != "benign").astype(int)).all()
    # both classes present
    assert set(df["label"].unique()) == {0, 1}


def test_reproducible(small_config):
    a = dg.generate_dataset(small_config)
    b = dg.generate_dataset(small_config)
    # same seed -> identical label distribution and row count
    assert len(a) == len(b)
    assert a["attack_cat"].value_counts().to_dict() == b["attack_cat"].value_counts().to_dict()


def test_quality_issues_injected(small_config):
    df = dg.generate_dataset(small_config, inject_quality_issues=True)
    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    assert df.duplicated(subset=feat).sum() > 0        # duplicates present for B3
    assert df[feat].isna().sum().sum() > 0             # missing values present


def test_module_b_no_leakage_and_shapes(dataset):
    ds = dataset
    # identifiers are gone from the modelling matrix (B5)
    assert "flow_id" not in ds.feature_names
    assert dg.CATEGORY_COLUMN not in ds.feature_names
    # shapes line up
    assert ds.X_train.shape[0] == ds.y_train.shape[0]
    assert ds.X_test.shape[1] == ds.X_train.shape[1]
    # class weights computed for the imbalance (B3)
    assert set(ds.class_weight) == {0, 1}
    assert np.isfinite(ds.feature_ranges).all()


def test_transforms_fit_on_train_only(dataset):
    # StandardScaler fit on train => train columns roughly zero-mean.
    num = len([n for n in dataset.feature_names if n.startswith("num__")])
    assert abs(dataset.X_train[:, :num].mean()) < 0.2


def test_imputer_is_inside_preprocessor_and_fit_on_train(small_config):
    """Audit #11: imputation is learned by the preprocessor, from train only."""
    from redblue.module_b_data import clean, prepare

    from sklearn.model_selection import train_test_split

    df = dg.generate_dataset(small_config)                    # contains NaNs
    cleaned = clean(df)
    assert cleaned[dg.NUMERIC_FEATURES].isna().any().any()    # clean() no longer fills
    ds = prepare(small_config, df=df, save=False)
    assert not np.isnan(ds.X_train).any() and not np.isnan(ds.X_test).any()

    # Rebuild the exact training split prepare() uses, then compare medians.
    seed, d = small_config["seed"], small_config["data"]
    X = cleaned[dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES]
    y = cleaned[dg.LABEL_COLUMN].to_numpy()
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=d["test_size"], stratify=y, random_state=seed)
    Xtr, _ = train_test_split(Xtr, test_size=d["val_size"] / (1 - d["test_size"]),
                              stratify=ytr, random_state=seed)
    imputer = ds.preprocessor.named_transformers_["num"].named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_, Xtr[dg.NUMERIC_FEATURES].median().to_numpy())


def test_shared_rows_check_is_a_hard_assert():
    """Audit #11: identical train/test rows must raise, not just log."""
    import pandas as pd
    import pytest
    from redblue.module_b_data import _assert_no_leakage

    row = {c: 1 for c in dg.NUMERIC_FEATURES} | {"proto": "tcp", "service": "http"}
    tr = pd.DataFrame([row, row | {"duration": 2}])
    te = pd.DataFrame([row])
    with pytest.raises(AssertionError, match="leakage"):
        _assert_no_leakage(tr, te)
