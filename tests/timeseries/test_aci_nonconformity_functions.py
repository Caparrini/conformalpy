"""Tests for ACI classifier with different nonconformity functions.

Verifies that AdaptiveConformalClassifier correctly uses the nonconformity
function specified at construction time (not just hardcoded LAC).
"""

import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    hinge_nonconformity,
    lac_nonconformity,
)
from conformalpy.timeseries import AdaptiveConformalClassifier


@pytest.fixture
def classification_setup():
    """Generate classification data with fitted model."""
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=5,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model, X_calib, y_calib, X_test, y_test


class TestACIWithHingeNonconformity:
    """Test ACI with hinge nonconformity function."""

    def test_hinge_calibrate_and_predict(self, classification_setup):
        """ACI with hinge should calibrate and predict without error."""
        model, X_calib, y_calib, X_test, _ = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=hinge_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)
        pred_sets = aci.predict(X_test)

        assert len(pred_sets) == len(X_test)
        for ps in pred_sets:
            assert isinstance(ps, list)

    def test_hinge_coverage(self, classification_setup):
        """ACI with hinge should achieve reasonable coverage."""
        model, X_calib, y_calib, X_test, y_test = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=hinge_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)
        coverage = aci.score(X_test, y_test)

        # Coverage should be reasonably close to target
        assert coverage >= 0.75, f"Hinge coverage {coverage:.3f} too low"

    def test_hinge_update_cycle(self, classification_setup):
        """ACI with hinge should work in the update loop."""
        model, X_calib, y_calib, X_test, y_test = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=hinge_nonconformity,
            target_coverage=0.9,
            gamma=0.05,
        )
        aci.calibrate(X_calib, y_calib)

        for i in range(min(20, len(X_test))):
            pred_sets = aci.predict(X_test[i : i + 1])
            assert len(pred_sets) == 1
            aci.update(X_test[i : i + 1], y_test[i : i + 1])

        assert aci.n_updates_ == min(20, len(X_test))
        assert 0 <= aci.current_coverage <= 1


class TestACIWithAPSNonconformity:
    """Test ACI with APS nonconformity function."""

    def test_aps_calibrate_and_predict(self, classification_setup):
        """ACI with APS should calibrate and predict without error."""
        model, X_calib, y_calib, X_test, _ = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=aps_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)
        pred_sets = aci.predict(X_test)

        assert len(pred_sets) == len(X_test)

    def test_aps_coverage(self, classification_setup):
        """ACI with APS should achieve reasonable coverage."""
        model, X_calib, y_calib, X_test, y_test = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=aps_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)
        coverage = aci.score(X_test, y_test)

        assert coverage >= 0.75, f"APS coverage {coverage:.3f} too low"

    def test_aps_update_cycle(self, classification_setup):
        """ACI with APS should work in the update loop."""
        model, X_calib, y_calib, X_test, y_test = classification_setup
        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=aps_nonconformity,
            target_coverage=0.9,
            gamma=0.05,
        )
        aci.calibrate(X_calib, y_calib)

        for i in range(min(20, len(X_test))):
            aci.update(X_test[i : i + 1], y_test[i : i + 1])

        assert aci.n_updates_ == min(20, len(X_test))


class TestACIDifferentScoresDiffer:
    """Verify that different nonconformity functions produce different results."""

    def test_lac_vs_hinge_produce_different_sets(self, classification_setup):
        """LAC and Hinge should produce different prediction sets (for 3+ classes)."""
        model, X_calib, y_calib, X_test, _ = classification_setup

        aci_lac = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.9,
        )
        aci_lac.calibrate(X_calib, y_calib)
        sets_lac = aci_lac.predict(X_test)

        aci_hinge = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=hinge_nonconformity,
            target_coverage=0.9,
        )
        aci_hinge.calibrate(X_calib, y_calib)
        sets_hinge = aci_hinge.predict(X_test)

        # With 3 classes, LAC and Hinge should differ for at least some samples
        differences = sum(1 for s1, s2 in zip(sets_lac, sets_hinge) if set(s1) != set(s2))
        assert differences > 0, "LAC and Hinge should produce different sets for multiclass"
