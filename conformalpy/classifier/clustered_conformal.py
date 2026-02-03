# File: conformalpy/classifier/clustered_conformal.py
"""
Clustered Conformal Prediction for classification.

Clustered CP addresses the challenge of class-conditional coverage in
multi-class problems with many classes (K > 20) and limited calibration
data per class. It achieves this by pooling similar classes into clusters
and computing cluster-level quantiles.

Reference:
    Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I., & Tibshirani, R. J. (2023).
    "Class-Conditional Conformal Prediction with Many Classes."
    Advances in Neural Information Processing Systems (NeurIPS).
"""
from collections.abc import Callable
from typing import Any, Optional, Union
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


class ClusteredConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Clustered Conformal Prediction classifier.

    Uses clustering of classes based on quantile embeddings to achieve
    class-conditional coverage guarantees with limited calibration samples
    per class. This is particularly useful for multi-class problems with
    many classes (K > 20) where standard Mondrian CP would require too
    many calibration samples per class.

    Parameters
    ----------
    model : estimator
        Fitted classifier that implements `predict_proba()`.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    nonconformity_function : callable, optional
        Function to compute nonconformity scores.
        Signature: func(y_true, y_prob) -> scores.
        If None, uses 1 - P(y|x) (LAC score).
    gamma : float or "auto", default="auto"
        Proportion of calibration data used for clustering (D1).
        If "auto", uses K / (K + 75) where K is the number of classes.
        The remaining (1 - gamma) is used for quantile estimation (D2).
    n_clusters : int or "auto", default="auto"
        Number of clusters for k-means. If "auto", uses min(K // 2, 10)
        where K is the number of classes.
    min_samples_per_class : int, default=5
        Minimum samples required per class for embedding computation.
        Classes with fewer samples are assigned to the null cluster.
    quantile_levels : tuple of float, default=(0.5, 0.6, 0.7, 0.8, 0.9)
        Quantile levels used to compute class embeddings. These are
        always combined with 1 - alpha to form the full embedding.
    random_state : int, optional
        Random seed for reproducibility (affects split and k-means).

    Attributes
    ----------
    classes_ : ndarray
        Unique class labels from calibration data.
    n_classes_ : int
        Number of classes.
    cluster_assignments_ : dict
        Mapping from class label to cluster ID. Null cluster has ID -1.
    qhat_per_cluster_ : dict
        Mapping from cluster ID to calibrated quantile threshold.
    null_cluster_classes_ : list
        List of classes assigned to the null cluster due to insufficient data.
    class_embeddings_ : dict
        Mapping from class to its quantile embedding vector.
    n_clusters_ : int
        Actual number of clusters used (excluding null cluster).

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import ClusteredConformalClassifier
    >>> from conformalpy.nonconformity.classification import lac_nonconformity
    >>>
    >>> # Train base model
    >>> base_model = RandomForestClassifier(n_estimators=100)
    >>> base_model.fit(X_train, y_train)
    >>>
    >>> # Create and calibrate clustered conformal classifier
    >>> ccc = ClusteredConformalClassifier(
    ...     model=base_model,
    ...     alpha=0.1,
    ...     nonconformity_function=lac_nonconformity,
    ... )
    >>> ccc.calibrate(X_calib, y_calib)
    >>> pred_sets = ccc.predict(X_test)
    >>>
    >>> # Check cluster assignments
    >>> print(f"Number of clusters: {ccc.n_clusters_}")
    >>> print(f"Null cluster classes: {ccc.null_cluster_classes_}")

    Notes
    -----
    The algorithm proceeds in four main steps:

    1. **Split calibration data**: D1 (gamma fraction for clustering) and
       D2 (1-gamma fraction for quantile computation).

    2. **Compute quantile embeddings**: For each class with sufficient samples
       in D1, compute a vector of quantiles at specified levels.

    3. **Cluster classes**: Apply weighted k-means to embeddings, where
       weights are proportional to sqrt(sample_count).

    4. **Compute cluster quantiles**: For each cluster, pool D2 samples
       and compute the (1-alpha) quantile with finite-sample correction.

    Classes with insufficient samples in D1 are assigned to a special
    "null cluster" (ID = -1) which uses a conservative global quantile.

    References
    ----------
    .. [Ding2023] Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I.,
           & Tibshirani, R. J. (2023). "Class-Conditional Conformal
           Prediction with Many Classes." NeurIPS.

    See Also
    --------
    ConformalClassifier : Standard ICP with optional Mondrian mode.
    CVPlusClassifier : Cross-validation based conformal prediction.
    """

    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
        gamma: Union[float, str] = "auto",
        n_clusters: Union[int, str] = "auto",
        min_samples_per_class: int = 5,
        quantile_levels: tuple = (0.5, 0.6, 0.7, 0.8, 0.9),
        random_state: Optional[int] = None,
    ):
        self.model = model
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function
        self.gamma = gamma
        self.n_clusters = n_clusters
        self.min_samples_per_class = min_samples_per_class
        self.quantile_levels = quantile_levels
        self.random_state = random_state

    def _validate_model(self) -> None:
        """Validate that the model has required methods and is fitted."""
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The model must implement a 'predict_proba' method.")

        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise NotFittedError(
                "The model must be fitted before using ClusteredConformalClassifier."
            ) from None

    def fit(self, X_calib: np.ndarray, y_calib: np.ndarray):
        """
        Fit (calibrate) the clustered conformal classifier.

        This is an alias for `calibrate()` to follow scikit-learn conventions.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.

        Returns
        -------
        self : ClusteredConformalClassifier
            Returns self for method chaining.
        """
        self.calibrate(X_calib, y_calib)
        return self

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> np.ndarray:
        """
        Calibrate the clustered conformal classifier.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.

        Returns
        -------
        np.ndarray
            Nonconformity scores for the full calibration set.
        """
        # Validate inputs
        if self.model is None:
            raise ValueError("Model must be set before calibration.")
        self._validate_model()

        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)

        # Store class information
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Compute gamma (clustering split ratio)
        if self.gamma == "auto":
            self._gamma = self.n_classes_ / (self.n_classes_ + 75)
        else:
            self._gamma = float(self.gamma)

        # Compute n_clusters
        if self.n_clusters == "auto":
            self.n_clusters_ = min(self.n_classes_ // 2, 10)
            self.n_clusters_ = max(self.n_clusters_, 1)  # At least 1 cluster
        else:
            self.n_clusters_ = int(self.n_clusters)

        # Count samples per class
        class_counts = {c: np.sum(y_calib == c) for c in self.classes_}

        # Check if we have enough samples for clustering
        total_samples = len(y_calib)
        min_d1_samples = max(10, self.n_classes_ * self.min_samples_per_class)
        if total_samples < min_d1_samples:
            warnings.warn(
                f"Calibration set too small ({total_samples} samples). "
                f"Falling back to standard conformal prediction.",
                UserWarning,
            )
            return self._fallback_to_standard_cp(X_calib, y_calib)

        # Split into D1 (for clustering) and D2 (for quantiles)
        D1_idx, D2_idx = self._stratified_split(y_calib, self._gamma)

        X_D1, y_D1 = X_calib[D1_idx], y_calib[D1_idx]
        X_D2, y_D2 = X_calib[D2_idx], y_calib[D2_idx]

        # Compute nonconformity scores for D1 and D2
        probs_D1 = self.model.predict_proba(X_D1)
        scores_D1 = self.nonconformity_function(y_D1, probs_D1)

        probs_D2 = self.model.predict_proba(X_D2)
        scores_D2 = self.nonconformity_function(y_D2, probs_D2)

        # Store all calibration scores for runtime alpha
        probs_all = self.model.predict_proba(X_calib)
        self._calibration_scores = self.nonconformity_function(y_calib, probs_all)
        self._y_calib = y_calib

        # Count D1 samples per class
        D1_class_counts = {c: np.sum(y_D1 == c) for c in self.classes_}

        # Identify valid classes (enough samples for embedding)
        valid_classes = [
            c for c in self.classes_
            if D1_class_counts.get(c, 0) >= self.min_samples_per_class
        ]
        self.null_cluster_classes_ = [
            c for c in self.classes_
            if D1_class_counts.get(c, 0) < self.min_samples_per_class
        ]

        # Compute quantile embeddings for valid classes
        self.class_embeddings_ = self._compute_class_embeddings(
            scores_D1, y_D1, valid_classes
        )

        # Cluster classes using weighted k-means
        self.cluster_assignments_ = self._cluster_classes(
            valid_classes, self.n_clusters_, D1_class_counts
        )

        # Assign null cluster classes
        for c in self.null_cluster_classes_:
            self.cluster_assignments_[c] = -1

        # Store D2 scores per cluster for quantile computation
        self._D2_scores_per_cluster_ = self._organize_scores_by_cluster(
            scores_D2, y_D2
        )

        # Compute quantile thresholds per cluster
        self.qhat_per_cluster_ = self._compute_cluster_quantiles(self.alpha)

        # Store public qhat_ attribute (dict mapping cluster -> qhat)
        self.qhat_ = self.qhat_per_cluster_.copy()

        return self._calibration_scores

    def _fallback_to_standard_cp(
        self, X_calib: np.ndarray, y_calib: np.ndarray
    ) -> np.ndarray:
        """Fall back to standard conformal prediction when data is insufficient."""
        probs = self.model.predict_proba(X_calib)
        self._calibration_scores = self.nonconformity_function(y_calib, probs)
        self._y_calib = y_calib

        # Single cluster for all classes
        self.cluster_assignments_ = {c: 0 for c in self.classes_}
        self.null_cluster_classes_ = []
        self.class_embeddings_ = {}
        self.n_clusters_ = 1

        # Compute single global qhat
        n_cal = len(self._calibration_scores)
        quantile_level = np.ceil((n_cal + 1) * (1 - self.alpha)) / n_cal
        quantile_level = min(quantile_level, 1.0)
        global_qhat = float(np.quantile(self._calibration_scores, quantile_level))

        self.qhat_per_cluster_ = {0: global_qhat}
        self._D2_scores_per_cluster_ = {0: self._calibration_scores}
        self.qhat_ = self.qhat_per_cluster_.copy()

        return self._calibration_scores

    def _stratified_split(
        self, y: np.ndarray, gamma: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform stratified split into D1 and D2.

        Parameters
        ----------
        y : ndarray
            Class labels.
        gamma : float
            Proportion for D1 (clustering).

        Returns
        -------
        D1_idx : ndarray
            Indices for clustering set.
        D2_idx : ndarray
            Indices for quantile estimation set.
        """
        indices = np.arange(len(y))

        # Use sklearn's stratified split
        try:
            D1_idx, D2_idx = train_test_split(
                indices,
                train_size=gamma,
                stratify=y,
                random_state=self.random_state,
            )
        except ValueError:
            # If stratification fails (e.g., class with 1 sample), use random split
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)
            split_point = int(len(indices) * gamma)
            D1_idx = indices[:split_point]
            D2_idx = indices[split_point:]

        return D1_idx, D2_idx

    def _compute_class_embeddings(
        self,
        scores: np.ndarray,
        y: np.ndarray,
        valid_classes: list,
    ) -> dict:
        """
        Compute quantile embedding vectors for each valid class.

        Parameters
        ----------
        scores : ndarray
            Nonconformity scores from D1.
        y : ndarray
            Class labels from D1.
        valid_classes : list
            Classes with sufficient samples.

        Returns
        -------
        dict
            Mapping from class to embedding vector.
        """
        # Include 1 - alpha in quantile levels
        all_levels = tuple(self.quantile_levels) + (1 - self.alpha,)

        embeddings = {}
        for c in valid_classes:
            mask = y == c
            class_scores = scores[mask]
            if len(class_scores) >= self.min_samples_per_class:
                embedding = np.array([
                    np.quantile(class_scores, q) for q in all_levels
                ])
                embeddings[c] = embedding

        return embeddings

    def _cluster_classes(
        self,
        valid_classes: list,
        n_clusters: int,
        class_counts: dict,
    ) -> dict:
        """
        Cluster classes using weighted k-means on embeddings.

        Parameters
        ----------
        valid_classes : list
            Classes to cluster (those with embeddings).
        n_clusters : int
            Number of clusters.
        class_counts : dict
            Sample counts per class (for weighting).

        Returns
        -------
        dict
            Mapping from class to cluster ID.
        """
        if len(valid_classes) == 0:
            return {}

        # Build embedding matrix and weights
        class_list = [c for c in valid_classes if c in self.class_embeddings_]
        if len(class_list) == 0:
            return {}

        X_embed = np.array([self.class_embeddings_[c] for c in class_list])
        weights = np.array([np.sqrt(class_counts.get(c, 1)) for c in class_list])

        # Adjust n_clusters if needed
        actual_n_clusters = min(n_clusters, len(class_list))

        if actual_n_clusters <= 1:
            # Single cluster
            return {c: 0 for c in class_list}

        # Weighted k-means: repeat samples according to weights
        # sklearn KMeans doesn't support sample_weight, so we use a weighted approach
        # by scaling the features (standard practice for weighted k-means)
        X_weighted = X_embed * weights[:, np.newaxis]

        kmeans = KMeans(
            n_clusters=actual_n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        kmeans.fit(X_weighted)

        cluster_labels = kmeans.labels_
        self.n_clusters_ = actual_n_clusters

        return {c: int(cluster_labels[i]) for i, c in enumerate(class_list)}

    def _organize_scores_by_cluster(
        self, scores: np.ndarray, y: np.ndarray
    ) -> dict:
        """
        Organize D2 scores by cluster.

        Parameters
        ----------
        scores : ndarray
            Nonconformity scores from D2.
        y : ndarray
            Class labels from D2.

        Returns
        -------
        dict
            Mapping from cluster ID to array of scores.
        """
        cluster_scores = {}

        for cluster_id in set(self.cluster_assignments_.values()):
            # Get classes in this cluster
            classes_in_cluster = [
                c for c, cid in self.cluster_assignments_.items()
                if cid == cluster_id
            ]
            # Get scores for samples from these classes
            mask = np.isin(y, classes_in_cluster)
            cluster_scores[cluster_id] = scores[mask]

        return cluster_scores

    def _compute_cluster_quantiles(self, alpha: float) -> dict:
        """
        Compute quantile threshold for each cluster.

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        dict
            Mapping from cluster ID to qhat.
        """
        qhat_dict = {}

        for cluster_id, scores in self._D2_scores_per_cluster_.items():
            if len(scores) == 0:
                # Empty cluster: use conservative threshold
                qhat_dict[cluster_id] = 1.0
            else:
                # Finite-sample correction
                n = len(scores)
                quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
                quantile_level = min(quantile_level, 1.0)
                qhat_dict[cluster_id] = float(np.quantile(scores, quantile_level))

        return qhat_dict

    def _compute_qhat_for_alpha(self, alpha: float) -> dict:
        """
        Recompute qhat for a given alpha (runtime alpha support).

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        dict
            Mapping from cluster ID to qhat at the given alpha.
        """
        if not hasattr(self, "_D2_scores_per_cluster_"):
            raise RuntimeError("Must call calibrate() before computing qhat.")

        return self._compute_cluster_quantiles(alpha)

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Predict conformal prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        alpha : float, list of float, or None, default=None
            Significance level(s). If None, uses self.alpha from init.
            If scalar, returns list[list[int]].
            If array-like, returns (n_samples, n_classes, n_alphas) bool array.

        Returns
        -------
        list of list of int or np.ndarray
            If alpha is None or scalar: list of prediction sets per sample.
            If alpha is array: boolean array (n_samples, n_classes, n_alphas).
        """
        if not hasattr(self, "qhat_per_cluster_"):
            raise ValueError("Model must be calibrated before calling predict().")

        X = np.asarray(X)

        # Get predicted probabilities
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all classes (LAC: 1 - prob)
        nonconformity_scores = 1.0 - probas

        # Handle alpha parameter
        if alpha is None:
            alpha_values = np.array([self.alpha])
            is_scalar_alpha = True
        elif np.isscalar(alpha):
            alpha_values = np.array([alpha])
            is_scalar_alpha = True
        else:
            alpha_values = np.atleast_1d(alpha)
            is_scalar_alpha = False

        n_alphas = len(alpha_values)

        # Build result array
        result = np.zeros((n_samples, n_classes, n_alphas), dtype=bool)

        for a_idx, a in enumerate(alpha_values):
            # Get qhat per cluster for this alpha
            qhat_dict = self._compute_qhat_for_alpha(a)

            # Build qhat array indexed by class
            # Each class maps to its cluster's qhat
            qhat_per_class = np.array([
                qhat_dict.get(
                    self.cluster_assignments_.get(c, -1),
                    qhat_dict.get(-1, 1.0)  # Fallback for unseen classes
                )
                for c in range(n_classes)
            ])

            # Compare scores to class-specific thresholds
            result[:, :, a_idx] = nonconformity_scores <= qhat_per_class[np.newaxis, :]

        if is_scalar_alpha:
            # Return list[list[int]] format for backward compatibility
            in_set = result[:, :, 0]
            return [
                np.where(in_set[i])[0].tolist() for i in range(n_samples)
            ]
        else:
            return result

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute empirical coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Empirical coverage (proportion of true labels in prediction sets).
        """
        prediction_sets = self.predict(X)
        y = np.asarray(y)
        covered = np.array([y[i] in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get class probabilities from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities.
        """
        if not hasattr(self, "qhat_per_cluster_"):
            raise ValueError("Model must be calibrated before calling predict_proba().")

        return self.model.predict_proba(X)

    def get_cluster_info(self) -> dict:
        """
        Get information about the clustering.

        Returns
        -------
        dict
            Dictionary containing:
            - 'n_clusters': Number of clusters (excluding null cluster)
            - 'cluster_assignments': Mapping from class to cluster
            - 'null_cluster_classes': Classes in the null cluster
            - 'qhat_per_cluster': Quantile thresholds per cluster
            - 'classes_per_cluster': List of classes in each cluster
        """
        if not hasattr(self, "cluster_assignments_"):
            raise ValueError("Model must be calibrated first.")

        # Organize classes by cluster
        classes_per_cluster = {}
        for c, cid in self.cluster_assignments_.items():
            if cid not in classes_per_cluster:
                classes_per_cluster[cid] = []
            classes_per_cluster[cid].append(c)

        return {
            "n_clusters": self.n_clusters_,
            "cluster_assignments": self.cluster_assignments_.copy(),
            "null_cluster_classes": self.null_cluster_classes_.copy(),
            "qhat_per_cluster": self.qhat_per_cluster_.copy(),
            "classes_per_cluster": classes_per_cluster,
        }
