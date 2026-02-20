# File: tests/test_theoretical_correctness.py
"""
Theoretical correctness tests for conformalpy.

These tests verify that conformalpy's implementations match the mathematical
formulations from the conformal prediction literature. They validate:

- Exact quantile computation for known values
- Finite-sample coverage guarantees under exchangeability
- Monotonicity properties of prediction intervals
- Uniformity of conformal p-values
- Risk control guarantees
"""

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    hinge_nonconformity,
    lac_nonconformity,
    raps_nonconformity,
    saps_nonconformity,
)
from conformalpy.nonconformity.regression import compute_conformal_quantile
from conformalpy.regressor import ConformalRegressor

# =============================================================================
# Quantile formula tests
# =============================================================================


class TestQuantileFormula:
    """Verify the finite-sample corrected quantile: ceil((n+1)(1-alpha))/n."""

    @pytest.mark.parametrize(
        "n, alpha, expected_level",
        [
            (10, 0.1, np.ceil(11 * 0.9) / 10),  # ceil(9.9)/10 = 10/10 = 1.0
            (50, 0.1, np.ceil(51 * 0.9) / 50),  # ceil(45.9)/50 = 46/50 = 0.92
            (100, 0.1, np.ceil(101 * 0.9) / 100),  # ceil(90.9)/100 = 91/100 = 0.91
            (1000, 0.1, np.ceil(1001 * 0.9) / 1000),  # ceil(900.9)/1000 = 901/1000
        ],
    )
    def test_quantile_formula_known_values(self, n, alpha, expected_level):
        """Quantile level matches ceil((n+1)(1-alpha))/n for known n."""
        scores = np.arange(1, n + 1, dtype=float)
        expected_level = min(expected_level, 1.0)
        expected_qhat = np.quantile(scores, expected_level)

        qhat = compute_conformal_quantile(scores, alpha)
        assert qhat == pytest.approx(expected_qhat), f"n={n}, alpha={alpha}: expected qhat={expected_qhat}, got {qhat}"

    def test_quantile_is_finite_sample_corrected(self):
        """Verify correction: quantile level > (1-alpha) for finite n."""
        scores = np.arange(1, 101, dtype=float)  # n=100
        alpha = 0.1

        # Without correction: level = 0.9 → quantile(scores, 0.9) = 90.1
        naive_q = np.quantile(scores, 1 - alpha)
        # With correction: level = ceil(101*0.9)/100 = 0.91
        corrected_q = compute_conformal_quantile(scores, alpha)

        assert corrected_q >= naive_q, "Finite-sample correction should produce >= naive quantile"

    def test_quantile_cap_at_one(self):
        """Very small n: quantile level is capped at 1.0."""
        scores = np.array([1.0, 2.0, 3.0])  # n=3
        alpha = 0.1
        # ceil(4 * 0.9) / 3 = ceil(3.6) / 3 = 4/3 ≈ 1.333 → capped at 1.0
        qhat = compute_conformal_quantile(scores, alpha)
        assert qhat == pytest.approx(3.0), "Should return max score when capped"


# =============================================================================
# Coverage guarantee tests (regression)
# =============================================================================


class TestCoverageGuaranteeRegression:
    """Verify P(Y ∈ C(X)) >= 1-α under exchangeability."""

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_guarantee_regression(self, alpha):
        """Mean coverage >= 1-alpha over repeated experiments with Gaussian data."""
        n_reps = 50
        coverages = []
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)
            local_rng = np.random.default_rng(seed)

            n = 500
            X = local_rng.normal(size=(n, 5))
            y = X @ local_rng.normal(size=5) + local_rng.normal(size=n) * 0.5

            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestRegressor(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            cr = ConformalRegressor(model=model, alpha=alpha)
            cr.calibrate(X_cal, y_cal)
            coverage = cr.score(X_test, y_test)
            coverages.append(coverage)

        mean_coverage = np.mean(coverages)
        # Allow small tolerance for finite-sample variation
        assert mean_coverage >= (1 - alpha) - 0.02, f"Mean coverage {mean_coverage:.4f} < {1 - alpha:.2f} - 0.02"


# =============================================================================
# Coverage guarantee tests (classification)
# =============================================================================


class TestCoverageGuaranteeClassification:
    """Verify P(Y ∈ C(X)) >= 1-α for classification."""

    @pytest.mark.parametrize(
        "score_fn, score_name",
        [
            (lac_nonconformity, "LAC"),
            (aps_nonconformity, "APS"),
        ],
    )
    def test_coverage_guarantee_classification(self, score_fn, score_name):
        """Mean coverage >= 1-alpha over repeated experiments."""
        alpha = 0.10
        n_reps = 50
        coverages = []
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)

            X, y = make_classification(
                n_samples=600,
                n_features=10,
                n_classes=3,
                n_informative=5,
                random_state=seed % (2**31),
            )
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestClassifier(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            cc = ConformalClassifier(
                model=model,
                alpha=alpha,
                nonconformity_function=score_fn,
            )
            cc.calibrate(X_cal, y_cal)
            pred_sets = cc.predict(X_test)

            covered = sum(1 for ps, yt in zip(pred_sets, y_test) if yt in ps)
            coverage = covered / len(y_test)
            coverages.append(coverage)

        mean_coverage = np.mean(coverages)
        assert mean_coverage >= (1 - alpha) - 0.02, (
            f"{score_name}: mean coverage {mean_coverage:.4f} < {1 - alpha:.2f} - 0.02"
        )


# =============================================================================
# Mondrian per-class coverage
# =============================================================================


class TestMondrianCoverage:
    """Verify per-class coverage >= 1-alpha with mondrian=True."""

    def test_mondrian_per_class_coverage(self):
        """Each class should achieve coverage >= 1-alpha independently."""
        alpha = 0.10
        n_reps = 30
        per_class_coverages = {0: [], 1: [], 2: []}
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)

            X, y = make_classification(
                n_samples=900,
                n_features=10,
                n_classes=3,
                n_informative=5,
                random_state=seed % (2**31),
            )
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestClassifier(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            cc = ConformalClassifier(
                model=model,
                alpha=alpha,
                nonconformity_function=lac_nonconformity,
                mondrian=True,
            )
            cc.calibrate(X_cal, y_cal)
            pred_sets = cc.predict(X_test)

            for cls in [0, 1, 2]:
                mask = y_test == cls
                if mask.sum() == 0:
                    continue
                covered = sum(
                    1
                    for ps, yt in zip(
                        [pred_sets[i] for i in range(len(y_test)) if mask[i]],
                        y_test[mask],
                    )
                    if yt in ps
                )
                cov = covered / mask.sum()
                per_class_coverages[cls].append(cov)

        for cls, covs in per_class_coverages.items():
            if len(covs) == 0:
                continue
            mean_cov = np.mean(covs)
            assert mean_cov >= (1 - alpha) - 0.03, f"Class {cls}: mean coverage {mean_cov:.4f} < {1 - alpha:.2f} - 0.03"


# =============================================================================
# Monotonicity: wider coverage → wider intervals
# =============================================================================


class TestIntervalWidthMonotonicity:
    """Wider coverage (smaller alpha) should produce wider intervals."""

    def test_interval_width_monotone_in_alpha(self):
        """For alpha_1 < alpha_2: mean_width(alpha_1) >= mean_width(alpha_2)."""
        rng = np.random.default_rng(42)
        n = 500
        X = rng.normal(size=(n, 5))
        y = X @ rng.normal(size=5) + rng.normal(size=n) * 0.5

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
        X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        alphas = [0.05, 0.10, 0.15, 0.20, 0.30]
        widths = []

        for alpha in alphas:
            cr = ConformalRegressor(model=model, alpha=alpha)
            cr.calibrate(X_cal, y_cal)
            intervals = cr.predict_interval(X_test)
            mean_width = np.mean(intervals[:, 1] - intervals[:, 0])
            widths.append(mean_width)

        # Width should be non-increasing as alpha increases
        for i in range(len(alphas) - 1):
            assert widths[i] >= widths[i + 1] - 1e-10, (
                f"Width not monotone: alpha={alphas[i]} width={widths[i]:.4f} "
                f"< alpha={alphas[i + 1]} width={widths[i + 1]:.4f}"
            )


# =============================================================================
# P-value uniformity
# =============================================================================


class TestPValueUniformity:
    """Conformal p-values should be ~Uniform(0,1) under exchangeability."""

    def test_pvalue_uniformity(self):
        """KS test for uniformity of conformal p-values."""
        rng = np.random.default_rng(42)
        n = 1000
        X = rng.normal(size=(n, 5))
        y = X @ rng.normal(size=5) + rng.normal(size=n) * 0.5

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
        X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Compute residuals on calibration set
        cal_residuals = np.abs(y_cal - model.predict(X_cal))
        test_residuals = np.abs(y_test - model.predict(X_test))

        # Compute conformal p-values for each test point
        p_values = []
        for r in test_residuals:
            # p-value = (1 + |{cal scores >= r}|) / (n_cal + 1)
            p = (1 + np.sum(cal_residuals >= r)) / (len(cal_residuals) + 1)
            p_values.append(p)

        p_values = np.array(p_values)

        # KS test against uniform distribution
        ks_stat, ks_pvalue = stats.kstest(p_values, "uniform")

        # Should not reject uniformity at 1% level
        assert ks_pvalue > 0.01, f"P-values not uniform: KS stat={ks_stat:.4f}, p={ks_pvalue:.4f}"


# =============================================================================
# CRC risk control
# =============================================================================


class TestCRCRiskControl:
    """Verify E[L] <= alpha for Conformal Risk Control."""

    def test_crc_risk_control(self):
        """Mean CRC risk <= alpha over multiple repetitions."""
        from conformalpy.risk_control import ConformalRiskController, miscoverage_loss

        alpha = 0.10
        n_reps = 30
        risks = []
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)

            X, y = make_classification(
                n_samples=600,
                n_features=10,
                n_classes=2,
                n_informative=5,
                random_state=seed % (2**31),
            )
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestClassifier(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            crc = ConformalRiskController(
                model=model,
                loss_function=miscoverage_loss,
                alpha=alpha,
            )
            crc.calibrate(X_cal, y_cal)
            pred_sets = crc.predict(X_test)

            losses = miscoverage_loss(y_test, pred_sets)
            risk = np.mean(losses)
            risks.append(risk)

        mean_risk = np.mean(risks)
        assert mean_risk <= alpha + 0.02, f"Mean risk {mean_risk:.4f} > alpha={alpha:.2f} + 0.02"


# =============================================================================
# Wrapped function dispatch correctness
# =============================================================================


class TestWrappedFunctionDispatch:
    """Verify that wrapped (lambda/partial) nonconformity functions work correctly."""

    @pytest.mark.parametrize(
        "wrapped_fn, name",
        [
            (lambda y, p: raps_nonconformity(y, p, k_reg=1, lambda_reg=0.1, random_state=42), "lambda-RAPS"),
            (lambda y, p: saps_nonconformity(y, p, lambda_reg=0.01, random_state=42), "lambda-SAPS"),
            (lambda y, p: aps_nonconformity(y, p, random_state=42), "lambda-APS"),
        ],
    )
    def test_wrapped_function_coverage(self, wrapped_fn, name):
        """Lambda-wrapped score functions must still achieve valid coverage."""
        alpha = 0.10
        n_reps = 30
        coverages = []
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)

            X, y = make_classification(
                n_samples=600,
                n_features=10,
                n_classes=3,
                n_informative=5,
                random_state=seed % (2**31),
            )
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestClassifier(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            cc = ConformalClassifier(
                model=model,
                alpha=alpha,
                nonconformity_function=wrapped_fn,
            )
            cc.calibrate(X_cal, y_cal)
            pred_sets = cc.predict(X_test)

            covered = sum(1 for ps, yt in zip(pred_sets, y_test) if yt in ps)
            coverage = covered / len(y_test)
            coverages.append(coverage)

        mean_coverage = np.mean(coverages)
        assert mean_coverage >= (1 - alpha) - 0.03, (
            f"{name}: mean coverage {mean_coverage:.4f} < {1 - alpha:.2f} - 0.03"
        )

    def test_hinge_coverage_multiclass(self):
        """Hinge nonconformity must achieve valid coverage for multiclass."""
        alpha = 0.10
        n_reps = 30
        coverages = []
        rng = np.random.default_rng(42)

        for _rep in range(n_reps):
            seed = rng.integers(0, 2**31)

            X, y = make_classification(
                n_samples=600,
                n_features=10,
                n_classes=3,
                n_informative=5,
                random_state=seed % (2**31),
            )
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=seed % (2**31))
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed % (2**31))

            model = RandomForestClassifier(n_estimators=50, random_state=seed % (2**31))
            model.fit(X_train, y_train)

            cc = ConformalClassifier(
                model=model,
                alpha=alpha,
                nonconformity_function=hinge_nonconformity,
            )
            cc.calibrate(X_cal, y_cal)
            pred_sets = cc.predict(X_test)

            covered = sum(1 for ps, yt in zip(pred_sets, y_test) if yt in ps)
            coverage = covered / len(y_test)
            coverages.append(coverage)

        mean_coverage = np.mean(coverages)
        assert mean_coverage >= (1 - alpha) - 0.03, f"Hinge: mean coverage {mean_coverage:.4f} < {1 - alpha:.2f} - 0.03"
