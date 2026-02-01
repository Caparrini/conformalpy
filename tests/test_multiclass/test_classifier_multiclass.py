# File: tests/test_multiclass/test_classifier_multiclass.py
"""
Tests for ConformalClassifier with multiclass (K > 2) data.

These tests verify that the classifier correctly handles multiclass problems
and maintains coverage guarantees.
"""
import numpy as np
import pytest
from sklearn.datasets import make_classification, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import (
    lac_nonconformity,
    aps_nonconformity,
    raps_nonconformity,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def multiclass_data_3():
    """3-class classification dataset."""
    X, y = make_classification(
        n_samples=1500,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


@pytest.fixture
def multiclass_data_5():
    """5-class classification dataset."""
    X, y = make_classification(
        n_samples=2500,
        n_features=15,
        n_informative=10,
        n_redundant=3,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


@pytest.fixture
def multiclass_data_10():
    """10-class classification dataset."""
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=15,
        n_redundant=3,
        n_classes=10,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


@pytest.fixture
def iris_data():
    """Iris dataset (3 classes, real data)."""
    X, y = load_iris(return_X_y=True)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


@pytest.fixture
def fitted_logreg_3class(multiclass_data_3):
    """Pre-fitted logistic regression for 3-class problem."""
    X_train, _, _, y_train, _, _ = multiclass_data_3
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def fitted_logreg_5class(multiclass_data_5):
    """Pre-fitted logistic regression for 5-class problem."""
    X_train, _, _, y_train, _, _ = multiclass_data_5
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def fitted_logreg_10class(multiclass_data_10):
    """Pre-fitted logistic regression for 10-class problem."""
    X_train, _, _, y_train, _, _ = multiclass_data_10
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def fitted_rf_iris(iris_data):
    """Pre-fitted random forest for Iris dataset."""
    X_train, _, _, y_train, _, _ = iris_data
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


# =============================================================================
# Test: n_classes_ Detection
# =============================================================================

class TestNClassesDetection:
    """Tests for detecting number of classes during calibration."""

    def test_calibrate_stores_n_classes_3(self, multiclass_data_3, fitted_logreg_3class):
        """n_classes_ should equal 3 for 3-class problem."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        assert hasattr(clf, 'n_classes_'), "Classifier should have n_classes_ attribute after calibration"
        assert clf.n_classes_ == 3, f"n_classes_ should be 3, got {clf.n_classes_}"

    def test_calibrate_stores_n_classes_5(self, multiclass_data_5, fitted_logreg_5class):
        """n_classes_ should equal 5 for 5-class problem."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_5

        clf = ConformalClassifier(
            model=fitted_logreg_5class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        assert hasattr(clf, 'n_classes_'), "Classifier should have n_classes_ attribute after calibration"
        assert clf.n_classes_ == 5, f"n_classes_ should be 5, got {clf.n_classes_}"

    def test_calibrate_stores_n_classes_10(self, multiclass_data_10, fitted_logreg_10class):
        """n_classes_ should equal 10 for 10-class problem."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_10

        clf = ConformalClassifier(
            model=fitted_logreg_10class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        assert hasattr(clf, 'n_classes_'), "Classifier should have n_classes_ attribute after calibration"
        assert clf.n_classes_ == 10, f"n_classes_ should be 10, got {clf.n_classes_}"

    def test_calibrate_stores_classes_array(self, multiclass_data_3, fitted_logreg_3class):
        """classes_ should contain unique class labels."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        assert hasattr(clf, 'classes_'), "Classifier should have classes_ attribute after calibration"
        np.testing.assert_array_equal(
            np.sort(clf.classes_),
            np.array([0, 1, 2]),
            err_msg="classes_ should contain [0, 1, 2]"
        )


# =============================================================================
# Test: Coverage Guarantees
# =============================================================================

class TestCoverageGuarantees:
    """Tests for coverage guarantees in multiclass problems."""

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_3class(self, multiclass_data_3, fitted_logreg_3class, alpha):
        """Coverage should be >= 1-alpha for 3-class problem."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        # Allow small statistical deviation (coverage should be approximately >= 1-alpha)
        # Using tolerance of 0.05 for finite sample effects
        expected_min = 1 - alpha - 0.05
        assert coverage >= expected_min, (
            f"Coverage {coverage:.3f} is below expected minimum {expected_min:.3f} "
            f"for alpha={alpha}"
        )

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_5class(self, multiclass_data_5, fitted_logreg_5class, alpha):
        """Coverage should be >= 1-alpha for 5-class problem."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_5

        clf = ConformalClassifier(
            model=fitted_logreg_5class,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.05
        assert coverage >= expected_min, (
            f"Coverage {coverage:.3f} is below expected minimum {expected_min:.3f} "
            f"for alpha={alpha}"
        )

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_10class(self, multiclass_data_10, fitted_logreg_10class, alpha):
        """Coverage should be >= 1-alpha for 10-class problem."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_10

        clf = ConformalClassifier(
            model=fitted_logreg_10class,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.05
        assert coverage >= expected_min, (
            f"Coverage {coverage:.3f} is below expected minimum {expected_min:.3f} "
            f"for alpha={alpha}"
        )

    def test_coverage_iris_real_data(self, iris_data, fitted_rf_iris):
        """Coverage should be >= 1-alpha for real Iris dataset."""
        _, X_cal, X_test, _, y_cal, y_test = iris_data
        alpha = 0.10

        clf = ConformalClassifier(
            model=fitted_rf_iris,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.10  # Larger tolerance for small dataset (n=30 test samples)
        assert coverage >= expected_min, (
            f"Coverage {coverage:.3f} is below expected minimum {expected_min:.3f}"
        )


# =============================================================================
# Test: Mondrian (Class-Conditional) CP
# =============================================================================

class TestMondrianMulticlass:
    """Tests for Mondrian conformal prediction with multiclass data."""

    def test_mondrian_qhat_dict_3class(self, multiclass_data_3, fitted_logreg_3class):
        """Mondrian should produce qhat dict with 3 entries."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        clf.calibrate(X_cal, y_cal)

        qhat = clf.get_qhat()

        assert isinstance(qhat, dict), "qhat should be a dict in Mondrian mode"
        assert len(qhat) == 3, f"qhat should have 3 entries, got {len(qhat)}"
        for c in [0, 1, 2]:
            assert c in qhat, f"Class {c} should be in qhat dict"
            assert isinstance(qhat[c], (float, np.floating)), f"qhat[{c}] should be float"

    def test_mondrian_qhat_dict_5class(self, multiclass_data_5, fitted_logreg_5class):
        """Mondrian should produce qhat dict with 5 entries."""
        _, X_cal, _, _, y_cal, _ = multiclass_data_5

        clf = ConformalClassifier(
            model=fitted_logreg_5class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        clf.calibrate(X_cal, y_cal)

        qhat = clf.get_qhat()

        assert isinstance(qhat, dict), "qhat should be a dict in Mondrian mode"
        assert len(qhat) == 5, f"qhat should have 5 entries, got {len(qhat)}"

    def test_mondrian_coverage_3class(self, multiclass_data_3, fitted_logreg_3class):
        """Mondrian should achieve coverage guarantee for 3-class problem."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3
        alpha = 0.10

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.05  # Mondrian may have more variance
        assert coverage >= expected_min, (
            f"Mondrian coverage {coverage:.3f} is below expected minimum {expected_min:.3f}"
        )


# =============================================================================
# Test: Prediction Set Validity
# =============================================================================

class TestPredictionSetValidity:
    """Tests for validity of prediction sets in multiclass problems."""

    def test_prediction_sets_contain_valid_classes_3class(
        self, multiclass_data_3, fitted_logreg_3class
    ):
        """All classes in prediction sets should be in range [0, K-1]."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        pred_sets = clf.predict(X_test)

        for i, ps in enumerate(pred_sets):
            for c in ps:
                assert 0 <= c <= 2, (
                    f"Sample {i}: class {c} is outside valid range [0, 2]"
                )

    def test_prediction_sets_contain_valid_classes_10class(
        self, multiclass_data_10, fitted_logreg_10class
    ):
        """All classes in prediction sets should be in range [0, K-1]."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_10

        clf = ConformalClassifier(
            model=fitted_logreg_10class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        pred_sets = clf.predict(X_test)

        for i, ps in enumerate(pred_sets):
            for c in ps:
                assert 0 <= c <= 9, (
                    f"Sample {i}: class {c} is outside valid range [0, 9]"
                )

    def test_prediction_sets_are_lists(self, multiclass_data_3, fitted_logreg_3class):
        """Prediction sets should be lists of integers."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        pred_sets = clf.predict(X_test)

        assert isinstance(pred_sets, list), "predict() should return a list"
        for ps in pred_sets:
            assert isinstance(ps, list), "Each prediction set should be a list"

    def test_lower_alpha_produces_larger_sets(
        self, multiclass_data_5, fitted_logreg_5class
    ):
        """Lower alpha should produce larger prediction sets on average."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_5

        # High alpha (smaller sets)
        clf_high = ConformalClassifier(
            model=fitted_logreg_5class,
            alpha=0.30,
            nonconformity_function=lac_nonconformity,
        )
        clf_high.calibrate(X_cal, y_cal)
        sets_high = clf_high.predict(X_test)
        avg_size_high = np.mean([len(ps) for ps in sets_high])

        # Low alpha (larger sets)
        clf_low = ConformalClassifier(
            model=fitted_logreg_5class,
            alpha=0.05,
            nonconformity_function=lac_nonconformity,
        )
        clf_low.calibrate(X_cal, y_cal)
        sets_low = clf_low.predict(X_test)
        avg_size_low = np.mean([len(ps) for ps in sets_low])

        assert avg_size_low > avg_size_high, (
            f"Lower alpha should produce larger sets: "
            f"alpha=0.05 gave avg size {avg_size_low:.2f}, "
            f"alpha=0.30 gave avg size {avg_size_high:.2f}"
        )


# =============================================================================
# Test: Different Nonconformity Functions
# =============================================================================

class TestNonconformityFunctions:
    """Tests for different nonconformity functions with multiclass data."""

    def test_aps_coverage_multiclass(self, multiclass_data_3, fitted_logreg_3class):
        """APS should achieve coverage guarantee for multiclass."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3
        alpha = 0.10

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=alpha,
            nonconformity_function=aps_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.05
        assert coverage >= expected_min, (
            f"APS coverage {coverage:.3f} is below expected minimum {expected_min:.3f}"
        )

    def test_raps_coverage_multiclass(self, multiclass_data_3, fitted_logreg_3class):
        """RAPS should achieve coverage guarantee for multiclass."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3
        alpha = 0.10

        def raps_func(y, probs):
            return raps_nonconformity(y, probs, k_reg=1, lambda_reg=0.1)

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=alpha,
            nonconformity_function=raps_func,
        )
        clf.calibrate(X_cal, y_cal)

        coverage = clf.score(X_test, y_test)

        expected_min = 1 - alpha - 0.05
        assert coverage >= expected_min, (
            f"RAPS coverage {coverage:.3f} is below expected minimum {expected_min:.3f}"
        )


# =============================================================================
# Test: P-values for Multiclass
# =============================================================================

class TestPValuesMulticlass:
    """Tests for p-value computation in multiclass problems."""

    def test_p_values_shape_3class(self, multiclass_data_3, fitted_logreg_3class):
        """P-values should have shape (n_samples, n_classes)."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        p_values = clf.predict_p_values(X_test)

        assert p_values.shape == (len(X_test), 3), (
            f"P-values shape should be ({len(X_test)}, 3), got {p_values.shape}"
        )

    def test_p_values_shape_10class(self, multiclass_data_10, fitted_logreg_10class):
        """P-values should have shape (n_samples, n_classes) for 10-class."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_10

        clf = ConformalClassifier(
            model=fitted_logreg_10class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        p_values = clf.predict_p_values(X_test)

        assert p_values.shape == (len(X_test), 10), (
            f"P-values shape should be ({len(X_test)}, 10), got {p_values.shape}"
        )

    def test_p_values_range(self, multiclass_data_3, fitted_logreg_3class):
        """P-values should be in range (0, 1]."""
        _, X_cal, X_test, _, y_cal, _ = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        p_values = clf.predict_p_values(X_test)

        assert np.all(p_values > 0), "P-values should be > 0"
        assert np.all(p_values <= 1), "P-values should be <= 1"


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================

class TestSklearnCompatibility:
    """Tests for sklearn API compatibility."""

    def test_fit_is_alias_for_calibrate(self, multiclass_data_3, fitted_logreg_3class):
        """fit() should work as alias for calibrate()."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # Use fit() instead of calibrate()
        result = clf.fit(X_cal, y_cal)

        # Should return self for chaining
        assert result is clf, "fit() should return self"

        # Should be calibrated
        assert clf._qhat is not None, "fit() should calibrate the classifier"

        # Should be able to predict
        pred_sets = clf.predict(X_test)
        assert len(pred_sets) == len(X_test)

    def test_score_returns_coverage(self, multiclass_data_3, fitted_logreg_3class):
        """score() should return coverage as a float."""
        _, X_cal, X_test, _, y_cal, y_test = multiclass_data_3

        clf = ConformalClassifier(
            model=fitted_logreg_3class,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X_cal, y_cal)

        score = clf.score(X_test, y_test)

        assert isinstance(score, float), "score() should return a float"
        assert 0 <= score <= 1, "score() should be between 0 and 1"
