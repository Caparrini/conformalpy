# File: tests/backends/test_backends.py
"""Tests for the backends module."""

import numpy as np
import pytest

from conformalpy.backends import (
    get_array_module,
    get_backend,
    get_device_info,
    is_gpu_available,
    set_backend,
    to_device,
    to_numpy,
)
from conformalpy.backends.array_backend import GPUAccelerator

# ============================================================================
# Backend Configuration Tests
# ============================================================================


class TestBackendConfiguration:
    """Tests for backend configuration functions."""

    def test_get_backend_default(self):
        """Test default backend is 'auto'."""
        # Reset to default
        set_backend("auto")
        assert get_backend() == "auto"

    def test_set_backend_cpu(self):
        """Test setting backend to CPU."""
        set_backend("cpu")
        assert get_backend() == "cpu"
        # Reset
        set_backend("auto")

    def test_set_backend_invalid_raises(self):
        """Test that invalid backend raises error."""
        with pytest.raises(ValueError, match="must be"):
            set_backend("invalid")

    def test_set_backend_gpu_without_gpu_raises(self):
        """Test that GPU backend without GPU raises error."""
        if is_gpu_available():
            pytest.skip("GPU is available")
        with pytest.raises(ValueError, match="not available"):
            set_backend("gpu")

    def test_is_gpu_available_returns_bool(self):
        """Test is_gpu_available returns boolean."""
        result = is_gpu_available()
        assert isinstance(result, bool)

    def test_get_device_info_structure(self):
        """Test get_device_info returns expected structure."""
        info = get_device_info()

        assert isinstance(info, dict)
        assert "gpu_available" in info
        assert "cupy_installed" in info
        assert "gpu_name" in info
        assert "gpu_memory" in info
        assert "cuda_version" in info
        assert "n_gpus" in info

        assert isinstance(info["gpu_available"], bool)
        assert isinstance(info["cupy_installed"], bool)
        assert isinstance(info["n_gpus"], int)


# ============================================================================
# Array Module Tests
# ============================================================================


class TestGetArrayModule:
    """Tests for get_array_module function."""

    def test_get_array_module_cpu(self):
        """Test get_array_module returns numpy when CPU mode."""
        set_backend("cpu")
        xp = get_array_module()
        assert xp is np
        set_backend("auto")

    def test_get_array_module_with_numpy_array(self):
        """Test get_array_module with numpy array returns numpy."""
        arr = np.array([1, 2, 3])
        xp = get_array_module(arr)
        assert xp is np

    def test_get_array_module_auto_without_gpu(self):
        """Test auto mode falls back to numpy without GPU."""
        if is_gpu_available():
            pytest.skip("GPU is available")
        set_backend("auto")
        xp = get_array_module()
        assert xp is np


# ============================================================================
# Array Conversion Tests
# ============================================================================


class TestToNumpy:
    """Tests for to_numpy function."""

    def test_to_numpy_from_numpy(self):
        """Test to_numpy with numpy array."""
        arr = np.array([1, 2, 3])
        result = to_numpy(arr)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_to_numpy_from_list(self):
        """Test to_numpy with list."""
        arr = [1, 2, 3]
        result = to_numpy(arr)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [1, 2, 3])

    def test_to_numpy_2d(self):
        """Test to_numpy with 2D array."""
        arr = np.array([[1, 2], [3, 4]])
        result = to_numpy(arr)

        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)


class TestToDevice:
    """Tests for to_device function."""

    def test_to_device_cpu(self):
        """Test to_device with CPU target."""
        arr = np.array([1, 2, 3])
        result = to_device(arr, "cpu")

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_to_device_invalid_raises(self):
        """Test to_device with invalid device raises error."""
        arr = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="must be"):
            to_device(arr, "invalid")

    def test_to_device_gpu_without_gpu_warns(self):
        """Test to_device with GPU target without GPU warns."""
        if is_gpu_available():
            pytest.skip("GPU is available")

        arr = np.array([1, 2, 3])
        with pytest.warns(RuntimeWarning, match="not available"):
            result = to_device(arr, "gpu")

        # Should still return valid array
        assert isinstance(result, np.ndarray)


# ============================================================================
# GPU Accelerator Tests (CPU Mode)
# ============================================================================


class TestGPUAcceleratorCPU:
    """Tests for GPUAccelerator in CPU mode."""

    def test_init_without_gpu(self):
        """Test GPUAccelerator initialization without GPU."""
        accel = GPUAccelerator(use_gpu=False)
        assert accel.xp is np
        assert accel.use_gpu is False

    def test_compute_lac_scores(self):
        """Test LAC score computation."""
        accel = GPUAccelerator(use_gpu=False)

        y_true = np.array([0, 1, 2])
        probas = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
                [0.2, 0.3, 0.5],
            ]
        )

        scores = accel.compute_lac_scores(y_true, probas)

        expected = np.array([1 - 0.7, 1 - 0.8, 1 - 0.5])
        np.testing.assert_array_almost_equal(scores, expected)

    def test_compute_quantile(self):
        """Test quantile computation."""
        accel = GPUAccelerator(use_gpu=False)

        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        q = accel.compute_quantile(scores, alpha=0.1)

        # Should be close to 90th percentile with correction
        assert isinstance(q, float)
        assert 0 <= q <= 1

    def test_predict_sets_batch(self):
        """Test batch prediction set generation."""
        accel = GPUAccelerator(use_gpu=False)

        probas = np.array(
            [
                [0.8, 0.2],  # scores: [0.2, 0.8], class 0 in set (0.2 <= 0.5)
                [0.4, 0.6],  # scores: [0.6, 0.4], class 1 in set (0.4 <= 0.5)
                [0.5, 0.5],  # scores: [0.5, 0.5], both in set (0.5 <= 0.5)
            ]
        )
        qhat = 0.5

        pred_sets = accel.predict_sets_batch(probas, qhat)

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == 3

        # Sample 0: Class 0 has score 0.2 <= 0.5, class 1 has score 0.8 > 0.5
        assert 0 in pred_sets[0]
        assert 1 not in pred_sets[0]

        # Sample 1: Class 0 has score 0.6 > 0.5, class 1 has score 0.4 <= 0.5
        assert 0 not in pred_sets[1]
        assert 1 in pred_sets[1]

        # Sample 2: Both classes have score 0.5 <= 0.5
        assert len(pred_sets[2]) == 2

    def test_compute_intervals_batch(self):
        """Test batch interval computation."""
        accel = GPUAccelerator(use_gpu=False)

        predictions = np.array([1.0, 2.0, 3.0])
        qhat = 0.5

        intervals = accel.compute_intervals_batch(predictions, qhat)

        assert intervals.shape == (3, 2)
        np.testing.assert_array_almost_equal(intervals, np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]]))


# ============================================================================
# Integration Tests
# ============================================================================


class TestBackendIntegration:
    """Integration tests for backend module."""

    def test_array_operations_cpu(self):
        """Test complete array operations flow on CPU."""
        set_backend("cpu")
        xp = get_array_module()

        # Create array
        arr = xp.array([1.0, 2.0, 3.0])

        # Operations
        result = xp.sum(arr)
        assert result == 6.0

        # Convert back
        np_arr = to_numpy(arr)
        assert isinstance(np_arr, np.ndarray)

        set_backend("auto")

    def test_accelerator_full_workflow(self):
        """Test GPUAccelerator full workflow."""
        np.random.seed(42)

        # Generate synthetic data
        n_samples = 100
        n_classes = 3

        y_true = np.random.randint(0, n_classes, n_samples)
        probas = np.random.dirichlet(np.ones(n_classes), n_samples)

        # Initialize accelerator (CPU mode)
        accel = GPUAccelerator(use_gpu=False)

        # Compute calibration scores
        scores = accel.compute_lac_scores(y_true, probas)
        assert scores.shape == (n_samples,)
        assert np.all(scores >= 0) and np.all(scores <= 1)

        # Compute quantile
        qhat = accel.compute_quantile(scores, alpha=0.1)
        assert isinstance(qhat, float)

        # Generate prediction sets
        test_probas = np.random.dirichlet(np.ones(n_classes), 20)
        pred_sets = accel.predict_sets_batch(test_probas, qhat)
        assert len(pred_sets) == 20

    def test_backend_state_isolation(self):
        """Test that backend state changes don't persist unexpectedly."""
        original = get_backend()

        set_backend("cpu")
        assert get_backend() == "cpu"

        set_backend("auto")
        assert get_backend() == "auto"

        # Restore original
        set_backend(original)


# ============================================================================
# GPU-Specific Tests (Skip if no GPU)
# ============================================================================


@pytest.mark.skipif(not is_gpu_available(), reason="GPU not available")
class TestGPUSpecific:
    """Tests that require GPU."""

    def test_get_array_module_gpu(self):
        """Test get_array_module returns cupy when GPU mode."""
        set_backend("gpu")
        xp = get_array_module()

        # Should be cupy module
        assert xp.__name__ == "cupy"

        set_backend("auto")

    def test_to_device_gpu(self):
        """Test to_device moves array to GPU."""
        arr = np.array([1, 2, 3])
        gpu_arr = to_device(arr, "gpu")

        # Should be cupy array
        assert type(gpu_arr).__module__.startswith("cupy")

        # Convert back
        cpu_arr = to_numpy(gpu_arr)
        np.testing.assert_array_equal(cpu_arr, arr)

    def test_accelerator_gpu_mode(self):
        """Test GPUAccelerator in GPU mode."""
        accel = GPUAccelerator(use_gpu=True)

        assert accel.use_gpu is True
        assert accel.xp.__name__ == "cupy"

    def test_gpu_device_info(self):
        """Test device info reports GPU correctly."""
        info = get_device_info()

        assert info["gpu_available"] is True
        assert info["cupy_installed"] is True
        assert info["n_gpus"] >= 1
        assert info["gpu_name"] is not None
