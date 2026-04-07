# File: tests/risk_control/test_risk_control.py
"""Tests for Conformal Risk Control."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.risk_control import (
    ConformalRiskController,
    fdr_loss,
    fnr_loss,
    miscoverage_loss,
    precision_loss,
    recall_loss,
    set_size_loss,
)
from conformalpy.risk_control.losses import weighted_loss

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def binary_classification_data():
    """Generate binary classification data."""
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_classes=2,
        weights=[0.7, 0.3],  # Imbalanced
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    return X_train, X_calib, X_test, y_train, y_calib, y_test


@pytest.fixture
def multiclass_data():
    """Generate multiclass classification data."""
    X, y = make_classification(
        n_samples=800,
        n_features=10,
        n_informative=5,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    return X_train, X_calib, X_test, y_train, y_calib, y_test


@pytest.fixture
def fitted_binary_model(binary_classification_data):
    """Return a fitted binary classifier."""
    X_train, _, _, y_train, _, _ = binary_classification_data
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def fitted_multiclass_model(multiclass_data):
    """Return a fitted multiclass classifier."""
    X_train, _, _, y_train, _, _ = multiclass_data
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


# ============================================================================
# Loss Function Tests
# ============================================================================


class TestMiscoverageLoss:
    """Tests for miscoverage_loss."""

    def test_basic_functionality(self):
        """Test basic miscoverage computation."""
        y_true = np.array([0, 1, 2])
        pred_sets = [[0, 1], [1], [0]]

        losses = miscoverage_loss(y_true, pred_sets)

        assert losses[0] == 0  # 0 in {0, 1}
        assert losses[1] == 0  # 1 in {1}
        assert losses[2] == 1  # 2 not in {0}

    def test_all_covered(self):
        """Test when all samples are covered."""
        y_true = np.array([0, 1, 2])
        pred_sets = [[0], [1], [2]]

        losses = miscoverage_loss(y_true, pred_sets)

        np.testing.assert_array_equal(losses, [0, 0, 0])

    def test_none_covered(self):
        """Test when no samples are covered."""
        y_true = np.array([0, 1, 2])
        pred_sets = [[1], [2], [0]]

        losses = miscoverage_loss(y_true, pred_sets)

        np.testing.assert_array_equal(losses, [1, 1, 1])

    def test_empty_sets(self):
        """Test with empty prediction sets."""
        y_true = np.array([0, 1])
        pred_sets = [[], []]

        losses = miscoverage_loss(y_true, pred_sets)

        np.testing.assert_array_equal(losses, [1, 1])


class TestFnrLoss:
    """Tests for fnr_loss."""

    def test_basic_functionality(self):
        """Test basic FNR loss computation."""
        y_true = np.array([0, 1, 1, 0])
        pred_sets = [[0], [0, 1], [0], [0, 1]]

        losses = fnr_loss(y_true, pred_sets)

        assert losses[0] == 0  # Negative sample
        assert losses[1] == 0  # Positive, covered
        assert losses[2] == 1  # Positive, not covered
        assert losses[3] == 0  # Negative sample

    def test_custom_positive_class(self):
        """Test with custom positive class."""
        y_true = np.array([0, 1, 2])
        pred_sets = [[0, 1], [1], [0, 1]]

        losses = fnr_loss(y_true, pred_sets, positive_class=2)

        assert losses[0] == 0  # Not positive class
        assert losses[1] == 0  # Not positive class
        assert losses[2] == 1  # Positive class, not covered

    def test_no_positives(self):
        """Test when no positive samples exist."""
        y_true = np.array([0, 0, 0])
        pred_sets = [[0], [1], []]

        losses = fnr_loss(y_true, pred_sets)

        np.testing.assert_array_equal(losses, [0, 0, 0])


class TestFdrLoss:
    """Tests for fdr_loss."""

    def test_basic_functionality(self):
        """Test basic FDR loss computation."""
        y_true = np.array([0, 1, 0, 1])
        pred_sets = [[0, 1], [0, 1], [0], [1]]

        losses = fdr_loss(y_true, pred_sets)

        assert losses[0] == 1  # 1 predicted, true is 0 (false discovery)
        assert losses[1] == 0  # 1 predicted, true is 1 (true discovery)
        assert losses[2] == 0  # 1 not predicted
        assert losses[3] == 0  # 1 predicted, true is 1

    def test_no_positive_predictions(self):
        """Test when positive class never predicted."""
        y_true = np.array([0, 1, 0])
        pred_sets = [[0], [0], [0]]

        losses = fdr_loss(y_true, pred_sets)

        np.testing.assert_array_equal(losses, [0, 0, 0])


class TestPrecisionRecallLoss:
    """Tests for precision_loss and recall_loss aliases."""

    def test_precision_equals_fdr(self):
        """Test that precision_loss equals fdr_loss."""
        y_true = np.array([0, 1, 0, 1])
        pred_sets = [[0, 1], [0, 1], [0], [1]]

        p_loss = precision_loss(y_true, pred_sets)
        f_loss = fdr_loss(y_true, pred_sets)

        np.testing.assert_array_equal(p_loss, f_loss)

    def test_recall_equals_fnr(self):
        """Test that recall_loss equals fnr_loss."""
        y_true = np.array([0, 1, 1, 0])
        pred_sets = [[0], [0, 1], [0], [0, 1]]

        r_loss = recall_loss(y_true, pred_sets)
        fnr = fnr_loss(y_true, pred_sets)

        np.testing.assert_array_equal(r_loss, fnr)


class TestSetSizeLoss:
    """Tests for set_size_loss."""

    def test_basic_functionality(self):
        """Test basic set size loss."""
        y_true = np.array([0, 1, 0])
        pred_sets = [[0], [0, 1], [0, 1, 2]]

        losses = set_size_loss(y_true, pred_sets, n_classes=3)

        np.testing.assert_almost_equal(losses[0], 1 / 3)
        np.testing.assert_almost_equal(losses[1], 2 / 3)
        np.testing.assert_almost_equal(losses[2], 1.0)

    def test_empty_sets(self):
        """Test with empty sets."""
        y_true = np.array([0, 1])
        pred_sets = [[], []]

        losses = set_size_loss(y_true, pred_sets, n_classes=2)

        np.testing.assert_array_equal(losses, [0, 0])


class TestWeightedLoss:
    """Tests for weighted_loss."""

    def test_basic_functionality(self):
        """Test weighted loss computation."""
        y_true = np.array([0, 1, 1])
        pred_sets = [[1], [0], [0, 1]]
        weights = {0: 1.0, 1: 5.0}

        losses = weighted_loss(y_true, pred_sets, weights)

        assert losses[0] == 1.0  # Class 0 not covered, weight 1
        assert losses[1] == 5.0  # Class 1 not covered, weight 5
        assert losses[2] == 0.0  # Covered

    def test_missing_weight_defaults_to_one(self):
        """Test that missing weights default to 1."""
        y_true = np.array([0, 2])
        pred_sets = [[1], [1]]
        weights = {0: 2.0}  # No weight for class 2

        losses = weighted_loss(y_true, pred_sets, weights)

        assert losses[0] == 2.0  # Has weight
        assert losses[1] == 1.0  # Default weight


# ============================================================================
# ConformalRiskController Tests
# ============================================================================


class TestConformalRiskControllerInit:
    """Tests for ConformalRiskController initialization."""

    def test_init_defaults(self, fitted_binary_model):
        """Test default parameter values."""
        crc = ConformalRiskController(model=fitted_binary_model)

        assert crc.alpha == 0.1
        assert crc.n_lambda == 100
        assert crc.lambda_min == 0.0
        assert crc.lambda_max == 1.0

    def test_init_custom_params(self, fitted_binary_model):
        """Test custom parameter values."""
        crc = ConformalRiskController(
            model=fitted_binary_model,
            loss_function=fnr_loss,
            alpha=0.05,
            n_lambda=50,
        )

        assert crc.alpha == 0.05
        assert crc.n_lambda == 50
        assert crc.loss_function == fnr_loss


class TestConformalRiskControllerValidation:
    """Tests for parameter validation."""

    def test_no_model_raises(self):
        """Test error when model is None."""
        crc = ConformalRiskController(model=None)
        with pytest.raises(ValueError, match="model must be provided"):
            crc.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_invalid_alpha_raises(self, fitted_binary_model):
        """Test error for invalid alpha."""
        crc = ConformalRiskController(model=fitted_binary_model, alpha=1.5)
        with pytest.raises(ValueError, match="alpha must be in"):
            crc.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_invalid_n_lambda_raises(self, fitted_binary_model):
        """Test error for invalid n_lambda."""
        crc = ConformalRiskController(model=fitted_binary_model, n_lambda=1)
        with pytest.raises(ValueError, match="n_lambda must be at least 2"):
            crc.calibrate(np.array([[1, 2]]), np.array([0]))


class TestConformalRiskControllerCalibrate:
    """Tests for calibrate method."""

    def test_calibrate_basic(self, binary_classification_data, fitted_binary_model):
        """Test basic calibration."""
        _, X_calib, _, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(
            model=fitted_binary_model,
            alpha=0.1,
        )
        result = crc.calibrate(X_calib, y_calib)

        assert result is crc  # Returns self
        assert crc.lambda_ is not None
        assert 0 <= crc.lambda_ <= 1
        assert crc.n_calib_ == len(y_calib)
        assert crc.lambda_grid_ is not None
        assert crc.risk_curve_ is not None

    def test_calibrate_with_fnr_loss(self, binary_classification_data, fitted_binary_model):
        """Test calibration with FNR loss."""
        _, X_calib, _, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(
            model=fitted_binary_model,
            loss_function=fnr_loss,
            alpha=0.1,
        )
        crc.calibrate(X_calib, y_calib)

        assert crc.lambda_ is not None
        assert crc.calibrated_risk <= 0.15  # Should be close to alpha

    def test_calibrate_stores_risk_curve(self, binary_classification_data, fitted_binary_model):
        """Test that calibration stores risk curve."""
        _, X_calib, _, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(
            model=fitted_binary_model,
            n_lambda=50,
        )
        crc.calibrate(X_calib, y_calib)

        lambdas, risks = crc.get_risk_curve()

        assert len(lambdas) == 50
        assert len(risks) == 50
        # Risk should generally decrease as lambda increases (larger sets)
        # But not strictly monotone due to discrete samples


class TestConformalRiskControllerPredict:
    """Tests for predict method."""

    def test_predict_before_calibrate_raises(self, fitted_binary_model):
        """Test error when predicting before calibration."""
        crc = ConformalRiskController(model=fitted_binary_model)
        with pytest.raises(ValueError, match="Must call calibrate"):
            crc.predict(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]))

    def test_predict_returns_list_of_lists(self, binary_classification_data, fitted_binary_model):
        """Test that predict returns list of lists."""
        _, X_calib, X_test, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model)
        crc.calibrate(X_calib, y_calib)
        pred_sets = crc.predict(X_test)

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(X_test)
        for s in pred_sets:
            assert isinstance(s, list)

    def test_predict_with_alpha_override(self, binary_classification_data, fitted_binary_model):
        """Test predict with runtime alpha override."""
        _, X_calib, X_test, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model, alpha=0.1)
        crc.calibrate(X_calib, y_calib)

        sets_default = crc.predict(X_test)
        sets_strict = crc.predict(X_test, alpha=0.05)  # Lower risk tolerance

        # Lower alpha should give larger sets on average
        avg_default = np.mean([len(s) for s in sets_default])
        avg_strict = np.mean([len(s) for s in sets_strict])
        assert avg_strict >= avg_default - 0.5  # Allow some tolerance

    def test_predict_single_sample(self, binary_classification_data, fitted_binary_model):
        """Test predict with single sample."""
        _, X_calib, X_test, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model)
        crc.calibrate(X_calib, y_calib)

        pred_sets = crc.predict(X_test[0])
        assert len(pred_sets) == 1


class TestConformalRiskControllerScore:
    """Tests for score method."""

    def test_score_returns_float(self, binary_classification_data, fitted_binary_model):
        """Test that score returns float in [0, 1]."""
        _, X_calib, X_test, _, y_calib, y_test = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model)
        crc.calibrate(X_calib, y_calib)
        score = crc.score(X_test, y_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1


class TestConformalRiskControllerComputeRisk:
    """Tests for compute_risk method."""

    def test_compute_risk_basic(self, binary_classification_data, fitted_binary_model):
        """Test compute_risk returns sensible value."""
        _, X_calib, X_test, _, y_calib, y_test = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model, alpha=0.1)
        crc.calibrate(X_calib, y_calib)
        risk = crc.compute_risk(X_test, y_test)

        assert isinstance(risk, float)
        assert 0 <= risk <= 1

    def test_compute_risk_with_fnr(self, binary_classification_data, fitted_binary_model):
        """Test compute_risk with FNR loss."""
        _, X_calib, X_test, _, y_calib, y_test = binary_classification_data

        crc = ConformalRiskController(
            model=fitted_binary_model,
            loss_function=fnr_loss,
            alpha=0.1,
        )
        crc.calibrate(X_calib, y_calib)
        fnr = crc.compute_risk(X_test, y_test)

        # FNR should be controlled
        assert fnr <= 0.25  # Allow some slack


class TestConformalRiskControllerCoverage:
    """Tests for compute_coverage method."""

    def test_compute_coverage(self, binary_classification_data, fitted_binary_model):
        """Test compute_coverage returns sensible value."""
        _, X_calib, X_test, _, y_calib, y_test = binary_classification_data

        crc = ConformalRiskController(model=fitted_binary_model, alpha=0.1)
        crc.calibrate(X_calib, y_calib)
        coverage = crc.compute_coverage(X_test, y_test)

        assert isinstance(coverage, float)
        assert 0 <= coverage <= 1
        # With miscoverage loss at alpha=0.1, coverage should be high
        assert coverage >= 0.8


# ============================================================================
# Integration Tests
# ============================================================================


class TestConformalRiskControlIntegration:
    """Integration tests for risk control."""

    def test_miscoverage_control(self, binary_classification_data):
        """Test that miscoverage is controlled."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_classification_data

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        alpha = 0.1
        crc = ConformalRiskController(
            model=model,
            loss_function=miscoverage_loss,
            alpha=alpha,
        )
        crc.calibrate(X_calib, y_calib)

        risk = crc.compute_risk(X_test, y_test)
        coverage = crc.compute_coverage(X_test, y_test)

        # Risk should be approximately controlled
        assert risk <= alpha + 0.1  # Allow slack
        assert coverage >= 1 - alpha - 0.1

    def test_fnr_control(self, binary_classification_data):
        """CRC should control E[fnr_loss] ≤ alpha (in expectation).

        Note: ``fnr_loss`` returns 0 for negative samples, so the
        per-sample expected loss equals ``P(Y=1) · FNR_conditional``,
        not the conditional FNR itself. We assert the per-sample mean
        with finite-sample slack — that is exactly the quantity CRC
        guarantees.
        """
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_classification_data

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        alpha = 0.15
        crc = ConformalRiskController(
            model=model,
            loss_function=fnr_loss,
            alpha=alpha,
        )
        crc.calibrate(X_calib, y_calib)

        pred_sets = crc.predict(X_test)

        per_sample_loss = float(fnr_loss(y_test, pred_sets).mean())
        # Per-sample expected fnr_loss is the quantity CRC controls.
        assert per_sample_loss <= alpha + 0.10

    def test_multiclass_works(self, multiclass_data, fitted_multiclass_model):
        """Test that risk control works with multiclass."""
        _, X_calib, X_test, _, y_calib, y_test = multiclass_data

        crc = ConformalRiskController(
            model=fitted_multiclass_model,
            alpha=0.1,
        )
        crc.calibrate(X_calib, y_calib)
        pred_sets = crc.predict(X_test)

        assert len(pred_sets) == len(X_test)

        # All prediction sets should contain valid class indices
        for s in pred_sets:
            for c in s:
                assert 0 <= c < 4

    def test_risk_curve_monotonicity(self, binary_classification_data, fitted_binary_model):
        """Test that risk curve is approximately monotone."""
        _, X_calib, _, _, y_calib, _ = binary_classification_data

        crc = ConformalRiskController(
            model=fitted_binary_model,
            n_lambda=20,
        )
        crc.calibrate(X_calib, y_calib)

        lambdas, risks = crc.get_risk_curve()

        # Risk should generally decrease as lambda increases (larger sets)
        # Check that first half has higher risk than second half on average
        half = len(risks) // 2
        avg_first_half = risks[:half].mean()
        avg_second_half = risks[half:].mean()

        # Not strictly monotone due to finite samples, but trend should hold
        assert avg_first_half >= avg_second_half - 0.2

    def test_alpha_sensitivity(self, binary_classification_data, fitted_binary_model):
        """Test that different alphas produce different lambdas."""
        _, X_calib, X_test, _, y_calib, y_test = binary_classification_data

        alphas = [0.05, 0.10, 0.20]
        lambdas = []
        avg_set_sizes = []

        for alpha in alphas:
            crc = ConformalRiskController(
                model=fitted_binary_model,
                alpha=alpha,
            )
            crc.calibrate(X_calib, y_calib)
            lambdas.append(crc.lambda_)

            pred_sets = crc.predict(X_test)
            avg_set_sizes.append(np.mean([len(s) for s in pred_sets]))

        # Lower alpha should give larger sets (lower lambda)
        # or at least not smaller sets
        assert avg_set_sizes[0] >= avg_set_sizes[2] - 0.5  # alpha=0.05 vs 0.20

    def test_get_risk_curve_before_calibrate_raises(self, fitted_binary_model):
        """Test error when getting risk curve before calibration."""
        crc = ConformalRiskController(model=fitted_binary_model)
        with pytest.raises(ValueError, match="Must calibrate"):
            crc.get_risk_curve()
