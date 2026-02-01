# File: tests/classifier/test_flexible_mondrian.py
"""
Tests for Flexible Mondrian conformal prediction.

Flexible Mondrian allows calibration per any grouping variable,
not just class labels. This ensures coverage guarantees within subgroups.
"""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def classification_data():
    """Generate classification data with group variable."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=2000,
        n_features=10,
        n_classes=2,
        random_state=42,
    )
    # Create a grouping variable (e.g., 3 regions)
    groups = np.random.choice([0, 1, 2], size=len(y))

    X_train, X_temp, y_train, y_temp, g_train, g_temp = train_test_split(
        X, y, groups, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test, g_calib, g_test = train_test_split(
        X_temp, y_temp, g_temp, test_size=0.5, random_state=42
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "groups_train": g_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "groups_calib": g_calib,
        "X_test": X_test,
        "y_test": y_test,
        "groups_test": g_test,
    }


@pytest.fixture
def fitted_model(classification_data):
    """Return a fitted classifier."""
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(classification_data["X_train"], classification_data["y_train"])
    return model


# =============================================================================
# Test: Calibration with Groups
# =============================================================================


class TestFlexibleMondrianCalibration:
    """Tests for flexible Mondrian calibration."""

    def test_calibrate_with_groups(self, fitted_model, classification_data):
        """Should calibrate separately per group."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=classification_data["groups_calib"],
        )

        # Should have qhat per group
        assert hasattr(cc, "qhat_per_group_")
        assert len(cc.qhat_per_group_) == 3  # 3 groups

    def test_qhat_per_group_differs(self, fitted_model, classification_data):
        """Different groups may have different qhat values."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=classification_data["groups_calib"],
        )

        qhats = list(cc.qhat_per_group_.values())
        # Not all qhats should be identical (very unlikely)
        assert len(set(qhats)) > 1 or len(qhats) == 1

    def test_groups_stored(self, fitted_model, classification_data):
        """Should store unique groups seen during calibration."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=classification_data["groups_calib"],
        )

        assert hasattr(cc, "groups_")
        assert set(cc.groups_) == {0, 1, 2}


# =============================================================================
# Test: Prediction with Groups
# =============================================================================


class TestFlexibleMondrianPrediction:
    """Tests for flexible Mondrian prediction."""

    def test_predict_with_groups(self, fitted_model, classification_data):
        """Should use group-specific qhat for prediction."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=classification_data["groups_calib"],
        )

        pred_sets = cc.predict(
            classification_data["X_test"],
            groups=classification_data["groups_test"],
        )

        assert len(pred_sets) == len(classification_data["X_test"])

    def test_coverage_per_group(self, fitted_model, classification_data):
        """Coverage should be >= 1-alpha for each group."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=classification_data["groups_calib"],
        )

        pred_sets = cc.predict(
            classification_data["X_test"],
            groups=classification_data["groups_test"],
        )

        y_test = classification_data["y_test"]
        groups_test = classification_data["groups_test"]

        # Check coverage per group
        for group in [0, 1, 2]:
            mask = groups_test == group
            if np.sum(mask) > 10:  # Only check if enough samples
                covered = [y_test[i] in pred_sets[i] for i in np.where(mask)[0]]
                coverage = np.mean(covered)
                # Allow tolerance for finite sample variance
                assert coverage >= 0.83, f"Group {group} coverage {coverage:.2f} < 0.83"


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestFlexibleMondrianEdgeCases:
    """Tests for edge cases."""

    def test_unseen_group_at_prediction(self, fitted_model, classification_data):
        """Should handle unseen groups at prediction time."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # Calibrate with only groups 0, 1
        mask = classification_data["groups_calib"] != 2
        cc.calibrate(
            classification_data["X_calib"][mask],
            classification_data["y_calib"][mask],
            groups=classification_data["groups_calib"][mask],
        )

        # Predict with group 2 (unseen) - should use fallback
        test_groups = np.array([2, 2, 2])
        pred_sets = cc.predict(
            classification_data["X_test"][:3],
            groups=test_groups,
        )

        # Should still return prediction sets
        assert len(pred_sets) == 3

    def test_single_group(self, fitted_model, classification_data):
        """Should work with single group (equivalent to standard CP)."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # All same group
        single_group = np.zeros(len(classification_data["y_calib"]), dtype=int)

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=single_group,
        )

        assert len(cc.qhat_per_group_) == 1

    def test_string_groups(self, fitted_model, classification_data):
        """Should work with string group labels."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # String groups
        group_map = {0: "north", 1: "south", 2: "east"}
        string_groups = np.array([group_map[g] for g in classification_data["groups_calib"]])

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
            groups=string_groups,
        )

        assert "north" in cc.qhat_per_group_
        assert "south" in cc.qhat_per_group_
        assert "east" in cc.qhat_per_group_


# =============================================================================
# Test: Backward Compatibility
# =============================================================================


class TestBackwardCompatibility:
    """Tests for backward compatibility with class-based Mondrian."""

    def test_mondrian_true_uses_classes(self, fitted_model, classification_data):
        """mondrian=True should still use class labels as groups."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
        )

        # Should have qhat per class (2 classes)
        assert hasattr(cc, "qhat_per_group_") or hasattr(cc, "qhat_per_class_")

    def test_no_groups_uses_global_qhat(self, fitted_model, classification_data):
        """Without groups, should use single global qhat."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cc = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=False,
        )

        cc.calibrate(
            classification_data["X_calib"],
            classification_data["y_calib"],
        )

        # Should have single qhat
        assert hasattr(cc, "qhat_")
