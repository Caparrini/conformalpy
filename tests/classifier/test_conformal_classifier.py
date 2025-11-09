# File: tests/classifier/test_conformal_classifier.py
from conformalpy.classifier.conformal_classifier import ConformalClassifier
from conformalpy.nonconformity.classification import prob_complement_nonconformity
from sklearn.exceptions import NotFittedError

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

@pytest.fixture
def dummy_binary_data():
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=6,
        n_classes=2,
        random_state=42
    )
    return train_test_split(X, y, test_size=0.2, random_state=42)


@pytest.fixture
def trained_logreg(dummy_binary_data):
    X_train, X_test, y_train, _ = dummy_binary_data
    model = LogisticRegression(solver='liblinear')
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def calib_data(dummy_binary_data):
    _, X_calib, _, y_calib = dummy_binary_data
    return X_calib, y_calib


def test_calibrate_icp_returns_correct_shape(trained_logreg, calib_data):
    X_calib, y_calib = calib_data

    clf = ConformalClassifier(
        model=trained_logreg,
        alpha=0.1,
        nonconformity_function=prob_complement_nonconformity
    )

    scores = clf.calibrate(X_calib, y_calib)
    assert scores.shape[0] == len(y_calib), "Nonconformity scores should match number of samples."


def test_calibrate_icp_qhat_is_float(trained_logreg, calib_data):
    X_calib, y_calib = calib_data

    clf = ConformalClassifier(
        model=trained_logreg,
        alpha=0.1,
        nonconformity_function=prob_complement_nonconformity
    )

    clf.calibrate(X_calib, y_calib)
    qhat = clf.get_qhat()

    assert isinstance(qhat, float), "qhat should be a float for standard ICP."


def test_calibrate_mondrian_qhat_is_dict(trained_logreg, calib_data):
    X_calib, y_calib = calib_data

    clf = ConformalClassifier(
        model=trained_logreg,
        alpha=0.1,
        nonconformity_function=prob_complement_nonconformity,
        mondrian=True
    )

    clf.calibrate(X_calib, y_calib)
    qhat = clf.get_qhat()

    assert isinstance(qhat, dict), "qhat should be a dict in Mondrian mode."
    for label in np.unique(y_calib):
        assert label in qhat, f"Label {label} should be present in qhat dict."


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.2])
def test_calibrate_with_different_alphas(trained_logreg, calib_data, alpha):
    X_calib, y_calib = calib_data
    clf = ConformalClassifier(
        model=trained_logreg,
        alpha=alpha,
        nonconformity_function=prob_complement_nonconformity
    )
    clf.calibrate(X_calib, y_calib)
    assert clf.alpha == alpha, f"Alpha should be set to {alpha}"


def test_raises_if_model_not_fitted():
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    with pytest.raises(NotFittedError):
        _ = ConformalClassifier(model=model)


def test_raises_without_nonconformity(trained_logreg, calib_data):
    X_calib, y_calib = calib_data
    clf = ConformalClassifier(model=trained_logreg)
    with pytest.raises(ValueError, match="Nonconformity function must be set"):
        clf.calibrate(X_calib, y_calib)
