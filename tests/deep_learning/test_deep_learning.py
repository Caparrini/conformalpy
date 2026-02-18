# File: tests/deep_learning/test_deep_learning.py
"""Tests for deep learning integration."""

import numpy as np
import pytest

from conformalpy.deep_learning import is_keras_available, is_torch_available

# ============================================================================
# Utility Function Tests
# ============================================================================


class TestAvailabilityFunctions:
    """Tests for availability check functions."""

    def test_is_torch_available_returns_bool(self):
        """Test is_torch_available returns boolean."""
        result = is_torch_available()
        assert isinstance(result, bool)

    def test_is_keras_available_returns_bool(self):
        """Test is_keras_available returns boolean."""
        result = is_keras_available()
        assert isinstance(result, bool)


class TestLazyImports:
    """Tests for lazy import behavior."""

    def test_import_torch_wrapper_without_torch_raises(self):
        """Test importing TorchClassifierWrapper without torch raises."""
        if is_torch_available():
            pytest.skip("PyTorch is available")

        import conformalpy.deep_learning as dl

        with pytest.raises(ImportError, match="requires PyTorch"):
            dl.TorchClassifierWrapper  # noqa: B018

    def test_import_keras_wrapper_without_keras_raises(self):
        """Test importing KerasClassifierWrapper without keras raises."""
        if is_keras_available():
            pytest.skip("Keras is available")

        import conformalpy.deep_learning as dl

        with pytest.raises(ImportError, match="requires Keras"):
            dl.KerasClassifierWrapper  # noqa: B018

    def test_invalid_attribute_raises(self):
        """Test accessing invalid attribute raises AttributeError."""
        import conformalpy.deep_learning as dl

        with pytest.raises(AttributeError, match="has no attribute"):
            _ = dl.NonExistentClass


# ============================================================================
# PyTorch Tests (Skip if not available)
# ============================================================================


@pytest.mark.skipif(not is_torch_available(), reason="PyTorch not available")
class TestTorchClassifierWrapper:
    """Tests for TorchClassifierWrapper."""

    @pytest.fixture
    def simple_torch_model(self):
        """Create a simple PyTorch classifier."""
        import torch.nn as nn

        class SimpleClassifier(nn.Module):
            def __init__(self, n_features=10, n_classes=3):
                super().__init__()
                self.fc = nn.Linear(n_features, n_classes)

            def forward(self, x):
                return self.fc(x)

        model = SimpleClassifier()
        model.eval()
        return model

    def test_wrapper_creation(self, simple_torch_model):
        """Test creating a wrapper."""
        from conformalpy.deep_learning import TorchClassifierWrapper

        wrapper = TorchClassifierWrapper(
            simple_torch_model,
            output_activation="softmax",
        )

        assert wrapper.model is simple_torch_model
        assert wrapper.output_activation == "softmax"

    def test_predict_proba_shape(self, simple_torch_model):
        """Test predict_proba returns correct shape."""
        from conformalpy.deep_learning import TorchClassifierWrapper

        wrapper = TorchClassifierWrapper(
            simple_torch_model,
            output_activation="softmax",
        )

        X = np.random.randn(20, 10).astype(np.float32)
        probas = wrapper.predict_proba(X)

        assert probas.shape == (20, 3)
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_returns_labels(self, simple_torch_model):
        """Test predict returns class labels."""
        from conformalpy.deep_learning import TorchClassifierWrapper

        wrapper = TorchClassifierWrapper(
            simple_torch_model,
            output_activation="softmax",
        )

        X = np.random.randn(20, 10).astype(np.float32)
        preds = wrapper.predict(X)

        assert preds.shape == (20,)
        assert np.all((preds >= 0) & (preds < 3))

    def test_sklearn_is_fitted(self, simple_torch_model):
        """Test __sklearn_is_fitted__ returns True."""
        from conformalpy.deep_learning import TorchClassifierWrapper

        wrapper = TorchClassifierWrapper(simple_torch_model)
        assert wrapper.__sklearn_is_fitted__() is True

    def test_invalid_activation_raises(self, simple_torch_model):
        """Test invalid activation raises error."""
        from conformalpy.deep_learning import TorchClassifierWrapper

        with pytest.raises(ValueError, match="output_activation"):
            TorchClassifierWrapper(
                simple_torch_model,
                output_activation="invalid",
            )

    def test_with_conformal_classifier(self, simple_torch_model):
        """Test integration with ConformalClassifier."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.deep_learning import TorchClassifierWrapper
        from conformalpy.nonconformity.classification import lac_nonconformity

        wrapper = TorchClassifierWrapper(
            simple_torch_model,
            output_activation="softmax",
        )

        # Generate data
        X = np.random.randn(100, 10).astype(np.float32)
        y = np.random.randint(0, 3, 100)

        # Use with conformal classifier
        cc = ConformalClassifier(
            model=wrapper,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X[:50], y[:50])
        pred_sets = cc.predict(X[50:])

        assert len(pred_sets) == 50
        assert all(isinstance(s, list) for s in pred_sets)


@pytest.mark.skipif(not is_torch_available(), reason="PyTorch not available")
class TestTorchRegressorWrapper:
    """Tests for TorchRegressorWrapper."""

    @pytest.fixture
    def simple_torch_regressor(self):
        """Create a simple PyTorch regressor."""
        import torch.nn as nn

        class SimpleRegressor(nn.Module):
            def __init__(self, n_features=10):
                super().__init__()
                self.fc = nn.Linear(n_features, 1)

            def forward(self, x):
                return self.fc(x)

        model = SimpleRegressor()
        model.eval()
        return model

    def test_wrapper_creation(self, simple_torch_regressor):
        """Test creating a wrapper."""
        from conformalpy.deep_learning import TorchRegressorWrapper

        wrapper = TorchRegressorWrapper(simple_torch_regressor)
        assert wrapper.model is simple_torch_regressor

    def test_predict_shape(self, simple_torch_regressor):
        """Test predict returns correct shape."""
        from conformalpy.deep_learning import TorchRegressorWrapper

        wrapper = TorchRegressorWrapper(simple_torch_regressor)

        X = np.random.randn(20, 10).astype(np.float32)
        preds = wrapper.predict(X)

        assert preds.shape == (20,)

    def test_with_conformal_regressor(self, simple_torch_regressor):
        """Test integration with ConformalRegressor."""
        from conformalpy.deep_learning import TorchRegressorWrapper
        from conformalpy.regressor import ConformalRegressor

        wrapper = TorchRegressorWrapper(simple_torch_regressor)

        # Generate data
        X = np.random.randn(100, 10).astype(np.float32)
        y = np.random.randn(100).astype(np.float32)

        # Use with conformal regressor
        cr = ConformalRegressor(model=wrapper, alpha=0.1)
        cr.calibrate(X[:50], y[:50])
        intervals = cr.predict_interval(X[50:])

        assert intervals.shape == (50, 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])


# ============================================================================
# Keras Tests (Skip if not available)
# ============================================================================


@pytest.mark.skipif(not is_keras_available(), reason="Keras not available")
class TestKerasClassifierWrapper:
    """Tests for KerasClassifierWrapper."""

    @pytest.fixture
    def simple_keras_model(self):
        """Create a simple Keras classifier."""
        try:
            import keras  # noqa: F401
            from keras.layers import Dense
            from keras.models import Sequential
        except ImportError:
            from tensorflow.keras.layers import Dense
            from tensorflow.keras.models import Sequential

        model = Sequential(
            [
                Dense(16, activation="relu", input_shape=(10,)),
                Dense(3, activation="softmax"),
            ]
        )
        return model

    def test_wrapper_creation(self, simple_keras_model):
        """Test creating a wrapper."""
        from conformalpy.deep_learning import KerasClassifierWrapper

        wrapper = KerasClassifierWrapper(simple_keras_model)
        assert wrapper.model is simple_keras_model

    def test_predict_proba_shape(self, simple_keras_model):
        """Test predict_proba returns correct shape."""
        from conformalpy.deep_learning import KerasClassifierWrapper

        wrapper = KerasClassifierWrapper(simple_keras_model)

        X = np.random.randn(20, 10).astype(np.float32)
        probas = wrapper.predict_proba(X)

        assert probas.shape == (20, 3)
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_returns_labels(self, simple_keras_model):
        """Test predict returns class labels."""
        from conformalpy.deep_learning import KerasClassifierWrapper

        wrapper = KerasClassifierWrapper(simple_keras_model)

        X = np.random.randn(20, 10).astype(np.float32)
        preds = wrapper.predict(X)

        assert preds.shape == (20,)
        assert np.all((preds >= 0) & (preds < 3))

    def test_sklearn_is_fitted(self, simple_keras_model):
        """Test __sklearn_is_fitted__ returns True."""
        from conformalpy.deep_learning import KerasClassifierWrapper

        wrapper = KerasClassifierWrapper(simple_keras_model)
        assert wrapper.__sklearn_is_fitted__() is True

    def test_with_conformal_classifier(self, simple_keras_model):
        """Test integration with ConformalClassifier."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.deep_learning import KerasClassifierWrapper
        from conformalpy.nonconformity.classification import lac_nonconformity

        wrapper = KerasClassifierWrapper(simple_keras_model)

        # Generate data
        X = np.random.randn(100, 10).astype(np.float32)
        y = np.random.randint(0, 3, 100)

        # Use with conformal classifier
        cc = ConformalClassifier(
            model=wrapper,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X[:50], y[:50])
        pred_sets = cc.predict(X[50:])

        assert len(pred_sets) == 50


@pytest.mark.skipif(not is_keras_available(), reason="Keras not available")
class TestKerasRegressorWrapper:
    """Tests for KerasRegressorWrapper."""

    @pytest.fixture
    def simple_keras_regressor(self):
        """Create a simple Keras regressor."""
        try:
            from keras.layers import Dense
            from keras.models import Sequential
        except ImportError:
            from tensorflow.keras.layers import Dense
            from tensorflow.keras.models import Sequential

        model = Sequential(
            [
                Dense(16, activation="relu", input_shape=(10,)),
                Dense(1),
            ]
        )
        return model

    def test_wrapper_creation(self, simple_keras_regressor):
        """Test creating a wrapper."""
        from conformalpy.deep_learning import KerasRegressorWrapper

        wrapper = KerasRegressorWrapper(simple_keras_regressor)
        assert wrapper.model is simple_keras_regressor

    def test_predict_shape(self, simple_keras_regressor):
        """Test predict returns correct shape."""
        from conformalpy.deep_learning import KerasRegressorWrapper

        wrapper = KerasRegressorWrapper(simple_keras_regressor)

        X = np.random.randn(20, 10).astype(np.float32)
        preds = wrapper.predict(X)

        assert preds.shape == (20,)

    def test_with_conformal_regressor(self, simple_keras_regressor):
        """Test integration with ConformalRegressor."""
        from conformalpy.deep_learning import KerasRegressorWrapper
        from conformalpy.regressor import ConformalRegressor

        wrapper = KerasRegressorWrapper(simple_keras_regressor)

        # Generate data
        X = np.random.randn(100, 10).astype(np.float32)
        y = np.random.randn(100).astype(np.float32)

        # Use with conformal regressor
        cr = ConformalRegressor(model=wrapper, alpha=0.1)
        cr.calibrate(X[:50], y[:50])
        intervals = cr.predict_interval(X[50:])

        assert intervals.shape == (50, 2)
