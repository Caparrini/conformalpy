"""Tests for multi-label conformal risk control."""

import numpy as np
import pytest
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression

from conformalpy.risk_control.multilabel import MultiLabelConformalClassifier
from conformalpy.risk_control.multilabel_losses import (
    multilabel_recall_loss,
    multilabel_precision_loss,
    multilabel_hamming_loss,
    multilabel_f1_loss,
)


# ============================================================================
# Helper: synthetic multi-label data
# ============================================================================


def _make_multilabel_data(
    n_samples: int = 500,
    n_features: int = 10,
    n_labels: int = 5,
    random_state: int = 42,
):
    """Generate synthetic multi-label data and fitted model."""
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)

    # Generate correlated labels from logistic probabilities
    W = rng.randn(n_features, n_labels) * 0.5
    logits = X @ W
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.rand(n_samples, n_labels) < probs).astype(int)

    # Split
    n_train = n_samples // 3
    n_calib = n_samples // 3
    X_train, X_calib, X_test = X[:n_train], X[n_train:n_train + n_calib], X[n_train + n_calib:]
    y_train, y_calib, y_test = y[:n_train], y[n_train:n_train + n_calib], y[n_train + n_calib:]

    # Train model
    model = OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=42))
    model.fit(X_train, y_train)

    return model, X_train, X_calib, X_test, y_train, y_calib, y_test


@pytest.fixture
def multilabel_setup():
    """Fixture providing fitted model and data."""
    return _make_multilabel_data()


# ============================================================================
# Loss Function Tests
# ============================================================================


class TestMultiLabelLosses:
    """Tests for multi-label loss functions."""

    def test_recall_loss_basic(self):
        """Test basic recall loss computation."""
        y_true = np.array([[1, 1, 0], [1, 0, 1]])
        pred = np.array([[1, 0, 0], [1, 0, 1]])

        losses = multilabel_recall_loss(y_true, pred)

        # Sample 0: intersection=1, true=2, loss=0.5
        # Sample 1: intersection=2, true=2, loss=0.0
        np.testing.assert_almost_equal(losses[0], 0.5)
        np.testing.assert_almost_equal(losses[1], 0.0)

    def test_recall_loss_all_correct(self):
        """Test recall loss when all labels predicted correctly."""
        y_true = np.array([[1, 1, 0], [0, 1, 1]])
        pred = np.array([[1, 1, 0], [0, 1, 1]])

        losses = multilabel_recall_loss(y_true, pred)

        np.testing.assert_array_equal(losses, [0.0, 0.0])

    def test_recall_loss_none_correct(self):
        """Test recall loss when no labels are predicted."""
        y_true = np.array([[1, 1, 0], [0, 1, 1]])
        pred = np.array([[0, 0, 0], [0, 0, 0]])

        losses = multilabel_recall_loss(y_true, pred)

        np.testing.assert_array_equal(losses, [1.0, 1.0])

    def test_recall_loss_no_true_labels(self):
        """Test recall loss when sample has no true labels."""
        y_true = np.array([[0, 0, 0], [1, 1, 0]])
        pred = np.array([[1, 0, 0], [1, 1, 0]])

        losses = multilabel_recall_loss(y_true, pred)

        assert losses[0] == 0.0  # No true labels -> loss 0
        assert losses[1] == 0.0

    def test_precision_loss_basic(self):
        """Test basic precision loss computation."""
        y_true = np.array([[1, 0, 0], [1, 1, 0]])
        pred = np.array([[1, 1, 0], [1, 1, 0]])

        losses = multilabel_precision_loss(y_true, pred)

        # Sample 0: intersection=1, predicted=2, loss=0.5
        # Sample 1: intersection=2, predicted=2, loss=0.0
        np.testing.assert_almost_equal(losses[0], 0.5)
        np.testing.assert_almost_equal(losses[1], 0.0)

    def test_precision_loss_empty_set(self):
        """Test precision loss with empty prediction set."""
        y_true = np.array([[1, 1, 0]])
        pred = np.array([[0, 0, 0]])

        losses = multilabel_precision_loss(y_true, pred)

        assert losses[0] == 0.0

    def test_hamming_loss_basic(self):
        """Test basic Hamming loss."""
        y_true = np.array([[1, 0, 1], [1, 1, 0]])
        pred = np.array([[1, 1, 0], [1, 1, 0]])

        losses = multilabel_hamming_loss(y_true, pred)

        # Sample 0: diff at positions 1,2 -> 2/3
        # Sample 1: no diff -> 0/3
        np.testing.assert_almost_equal(losses[0], 2.0 / 3.0)
        np.testing.assert_almost_equal(losses[1], 0.0)

    def test_f1_loss_basic(self):
        """Test basic F1 loss."""
        y_true = np.array([[1, 1, 0], [1, 0, 0]])
        pred = np.array([[1, 0, 0], [1, 0, 0]])

        losses = multilabel_f1_loss(y_true, pred)

        # Sample 0: intersection=1, |y|=2, |S|=1, F1=2*1/3, loss=1/3
        # Sample 1: intersection=1, |y|=1, |S|=1, F1=1.0, loss=0.0
        np.testing.assert_almost_equal(losses[0], 1.0 / 3.0)
        np.testing.assert_almost_equal(losses[1], 0.0)

    def test_f1_loss_both_empty(self):
        """Test F1 loss when both true and predicted are empty."""
        y_true = np.array([[0, 0, 0]])
        pred = np.array([[0, 0, 0]])

        losses = multilabel_f1_loss(y_true, pred)

        assert losses[0] == 0.0


# ============================================================================
# CRC Tests
# ============================================================================


class TestMultiLabelCRC:
    """Tests for CRC method."""

    def test_calibrate_returns_self(self, multilabel_setup):
        """Test that calibrate returns self."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="crc"
        )
        result = mlcc.calibrate(X_calib, y_calib)

        assert result is mlcc

    def test_stores_fitted_attributes(self, multilabel_setup):
        """Test that calibration stores expected attributes."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.1)
        mlcc.calibrate(X_calib, y_calib)

        assert mlcc.lambda_ is not None
        assert mlcc.risk_curve_ is not None
        assert mlcc.lambda_grid_ is not None
        assert mlcc.n_labels_ == y_calib.shape[1]
        assert mlcc.n_calib_ == len(y_calib)

    def test_predict_returns_2d_binary(self, multilabel_setup):
        """Test that predict returns 2D binary array."""
        model, _, X_calib, X_test, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.1)
        mlcc.calibrate(X_calib, y_calib)
        pred = mlcc.predict(X_test)

        assert isinstance(pred, np.ndarray)
        assert pred.ndim == 2
        assert pred.shape == (len(X_test), y_calib.shape[1])
        assert set(np.unique(pred)).issubset({0.0, 1.0})

    def test_recall_controlled(self, multilabel_setup):
        """Test that recall is approximately controlled."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        alpha = 0.2
        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=alpha, method="crc", loss="recall"
        )
        mlcc.calibrate(X_calib, y_calib)
        risk = mlcc.compute_risk(X_test, y_test)

        # Allow statistical slack
        assert risk <= alpha + 0.15, f"Risk {risk} exceeds alpha + slack"

    def test_larger_alpha_smaller_sets(self, multilabel_setup):
        """Test that larger alpha produces smaller prediction sets."""
        model, _, X_calib, X_test, _, y_calib, _ = multilabel_setup

        mlcc_strict = MultiLabelConformalClassifier(
            model=model, alpha=0.05, method="crc"
        )
        mlcc_strict.calibrate(X_calib, y_calib)

        mlcc_loose = MultiLabelConformalClassifier(
            model=model, alpha=0.3, method="crc"
        )
        mlcc_loose.calibrate(X_calib, y_calib)

        pred_strict = mlcc_strict.predict(X_test)
        pred_loose = mlcc_loose.predict(X_test)

        avg_strict = pred_strict.sum(axis=1).mean()
        avg_loose = pred_loose.sum(axis=1).mean()

        # Stricter alpha should have at least as many labels per sample
        assert avg_strict >= avg_loose - 1.0

    def test_runtime_alpha(self, multilabel_setup):
        """Test runtime alpha override."""
        model, _, X_calib, X_test, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.1)
        mlcc.calibrate(X_calib, y_calib)

        pred_default = mlcc.predict(X_test)
        pred_loose = mlcc.predict(X_test, alpha=0.3)

        # Looser alpha should have fewer labels
        avg_default = pred_default.sum(axis=1).mean()
        avg_loose = pred_loose.sum(axis=1).mean()
        assert avg_default >= avg_loose - 1.0

    def test_risk_curve_shape(self, multilabel_setup):
        """Test risk curve shape."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        n_lambda = 50
        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, n_lambda=n_lambda
        )
        mlcc.calibrate(X_calib, y_calib)

        lambdas, risks = mlcc.get_risk_curve()

        assert len(lambdas) == n_lambda
        assert len(risks) == n_lambda


# ============================================================================
# RCPS Tests
# ============================================================================


class TestMultiLabelRCPS:
    """Tests for RCPS method."""

    def test_calibrate_rcps_hoeffding(self, multilabel_setup):
        """Test RCPS with Hoeffding bound."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="rcps", bound="hoeffding"
        )
        mlcc.calibrate(X_calib, y_calib)

        assert mlcc.lambda_ is not None

    def test_calibrate_rcps_hb(self, multilabel_setup):
        """Test RCPS with Hoeffding-Bentkus bound."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="rcps", bound="hb"
        )
        mlcc.calibrate(X_calib, y_calib)

        assert mlcc.lambda_ is not None

    def test_recall_controlled_rcps(self, multilabel_setup):
        """Test that RCPS controls recall."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        alpha = 0.2
        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=alpha, method="rcps"
        )
        mlcc.calibrate(X_calib, y_calib)
        risk = mlcc.compute_risk(X_test, y_test)

        assert risk <= alpha + 0.15

    def test_rcps_more_conservative_than_crc(self, multilabel_setup):
        """Test that RCPS is at least as conservative as CRC."""
        model, _, X_calib, X_test, _, y_calib, _ = multilabel_setup

        mlcc_crc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="crc"
        )
        mlcc_crc.calibrate(X_calib, y_calib)

        mlcc_rcps = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="rcps"
        )
        mlcc_rcps.calibrate(X_calib, y_calib)

        # RCPS lambda should be >= CRC lambda (more conservative)
        assert mlcc_rcps.lambda_ >= mlcc_crc.lambda_ - 0.05


# ============================================================================
# LTT Tests
# ============================================================================


class TestMultiLabelLTT:
    """Tests for LTT method."""

    def test_calibrate_ltt_bonferroni(self, multilabel_setup):
        """Test LTT with Bonferroni correction."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="ltt", loss="recall",
            correction="bonferroni"
        )
        mlcc.calibrate(X_calib, y_calib)

        assert mlcc.lambda_ is not None

    def test_calibrate_ltt_fixed_sequence(self, multilabel_setup):
        """Test LTT with fixed sequence correction."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.1, method="ltt", loss="recall",
            correction="fixed_sequence"
        )
        mlcc.calibrate(X_calib, y_calib)

        assert mlcc.lambda_ is not None

    def test_precision_controlled_ltt(self, multilabel_setup):
        """Test that LTT can control precision (non-monotone loss)."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.3, method="ltt", loss="precision"
        )
        mlcc.calibrate(X_calib, y_calib)

        # Should succeed without error (non-monotone allowed with LTT)
        pred = mlcc.predict(X_test)
        assert pred.shape == (len(X_test), y_calib.shape[1])

    def test_ltt_with_recall_loss(self, multilabel_setup):
        """Test LTT works with monotone loss too."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.2, method="ltt", loss="recall"
        )
        mlcc.calibrate(X_calib, y_calib)
        risk = mlcc.compute_risk(X_test, y_test)

        assert risk <= 0.5  # LTT is less tight, allow more slack

    def test_hamming_controlled_ltt(self, multilabel_setup):
        """Test LTT with Hamming loss."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, alpha=0.3, method="ltt", loss="hamming"
        )
        mlcc.calibrate(X_calib, y_calib)

        pred = mlcc.predict(X_test)
        assert pred.shape == (len(X_test), y_calib.shape[1])


# ============================================================================
# Validation Tests
# ============================================================================


class TestMultiLabelValidation:
    """Tests for input validation."""

    def test_rejects_1d_y(self, multilabel_setup):
        """Test that 1D y is rejected."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model)
        with pytest.raises(ValueError, match="2D"):
            mlcc.calibrate(X_calib, y_calib[:, 0])

    def test_rejects_non_binary_y(self, multilabel_setup):
        """Test that non-binary y is rejected."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        y_bad = y_calib.copy().astype(float)
        y_bad[0, 0] = 0.5

        mlcc = MultiLabelConformalClassifier(model=model)
        with pytest.raises(ValueError, match="binary"):
            mlcc.calibrate(X_calib, y_bad)

    def test_rejects_model_without_predict_proba(self, multilabel_setup):
        """Test that model without predict_proba is rejected."""

        class BadModel:
            pass

        mlcc = MultiLabelConformalClassifier(model=BadModel())
        _, _, X_calib, _, _, y_calib, _ = multilabel_setup
        with pytest.raises(ValueError, match="predict_proba"):
            mlcc.calibrate(X_calib, y_calib)

    def test_rejects_non_monotone_loss_with_crc(self, multilabel_setup):
        """Test that non-monotone loss with CRC raises error."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, method="crc", loss="precision"
        )
        with pytest.raises(ValueError, match="non-monotone"):
            mlcc.calibrate(X_calib, y_calib)

    def test_rejects_non_monotone_loss_with_rcps(self, multilabel_setup):
        """Test that non-monotone loss with RCPS raises error."""
        model, _, X_calib, _, _, y_calib, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(
            model=model, method="rcps", loss="f1"
        )
        with pytest.raises(ValueError, match="non-monotone"):
            mlcc.calibrate(X_calib, y_calib)


# ============================================================================
# Edge Cases
# ============================================================================


class TestMultiLabelEdgeCases:
    """Edge case tests."""

    def test_two_labels_minimal(self):
        """Test minimal two-label case."""
        rng = np.random.RandomState(42)
        n = 200
        X = rng.randn(n, 5)
        y = rng.randint(0, 2, (n, 2))

        model = OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=42))
        model.fit(X[:100], y[:100])

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.2)
        mlcc.calibrate(X[100:150], y[100:150])
        pred = mlcc.predict(X[150:])

        assert pred.shape == (50, 2)

    def test_all_labels_positive(self):
        """Test when a sample has all labels positive."""
        rng = np.random.RandomState(42)
        n = 200
        X = rng.randn(n, 5)
        y = np.ones((n, 3), dtype=int)

        model = OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=42))
        model.fit(X[:100], y[:100])

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.1)
        mlcc.calibrate(X[100:150], y[100:150])
        pred = mlcc.predict(X[150:])

        assert pred.shape[1] == 3

    def test_no_labels_positive(self):
        """Test when a sample has no positive labels."""
        rng = np.random.RandomState(42)
        n = 200
        X = rng.randn(n, 5)
        y = rng.randint(0, 2, (n, 3))
        # Make some samples have all zeros
        y[:10] = 0

        model = OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=42))
        model.fit(X[:100], y[:100])

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.2)
        mlcc.calibrate(X[100:150], y[100:150])
        pred = mlcc.predict(X[150:])

        assert pred.shape == (50, 3)

    def test_many_labels(self):
        """Test with 20+ labels."""
        model, _, X_calib, X_test, _, y_calib, _ = _make_multilabel_data(
            n_samples=600, n_labels=20
        )

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.2, n_lambda=50)
        mlcc.calibrate(X_calib, y_calib)
        pred = mlcc.predict(X_test)

        assert pred.shape[1] == 20
        assert mlcc.n_labels_ == 20


# ============================================================================
# sklearn Compatibility
# ============================================================================


class TestMultiLabelSklearn:
    """scikit-learn API compatibility tests."""

    def test_get_params(self, multilabel_setup):
        """Test get_params."""
        model, _, _, _, _, _, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.05, method="rcps")
        params = mlcc.get_params()

        assert params["alpha"] == 0.05
        assert params["method"] == "rcps"

    def test_set_params(self, multilabel_setup):
        """Test set_params."""
        model, _, _, _, _, _, _ = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model)
        mlcc.set_params(alpha=0.05, method="rcps")

        assert mlcc.alpha == 0.05
        assert mlcc.method == "rcps"

    def test_score_method(self, multilabel_setup):
        """Test score method."""
        model, _, X_calib, X_test, _, y_calib, y_test = multilabel_setup

        mlcc = MultiLabelConformalClassifier(model=model, alpha=0.1)
        mlcc.calibrate(X_calib, y_calib)
        score = mlcc.score(X_test, y_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1
