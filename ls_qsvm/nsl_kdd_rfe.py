"""
Recursive Feature Elimination (RFE) Module for NSL-KDD

This module implements:
1. RFE with Cross-Validation using LinearSVC
2. Feature importance ranking
3. Correlation-based feature filtering
4. Feature selection persistence
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, RFE
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import json
import os
import warnings

warnings.filterwarnings("ignore")


class RFEFeatureSelector:
    """
    Recursive Feature Elimination with Cross-Validation for feature selection.

    Features:
    - Uses LinearSVC or LogisticRegression as base estimator
    - Cross-validation for optimal feature count
    - Correlation-based redundancy removal
    - Feature importance ranking
    """

    def __init__(
        self,
        base_estimator="linear_svc",
        min_features=10,
        max_features=None,
        cv_folds=5,
        step=1,
        correlation_threshold=0.9,
        random_state=42,
    ):
        """
        Initialize RFE Feature Selector.

        Args:
            base_estimator: "linear_svc" or "logistic"
            min_features: Minimum features to select
            max_features: Maximum features to select (None for no limit)
            cv_folds: Number of cross-validation folds
            step: Number of features to remove at each iteration
            correlation_threshold: Remove features with correlation above this
            random_state: Random seed
        """
        self.base_estimator = base_estimator
        self.min_features = min_features
        self.max_features = max_features
        self.cv_folds = cv_folds
        self.step = step
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state

        # Fitted attributes
        self.selector_ = None
        self.feature_mask_ = None
        self.feature_ranking_ = None
        self.n_features_selected_ = None
        self.selected_feature_names_ = None
        self.cv_scores_ = None
        self.scaler_ = None

    def _create_estimator(self):
        """Create base estimator for RFE."""
        if self.base_estimator == "linear_svc":
            return LinearSVC(
                max_iter=10000,
                random_state=self.random_state,
                dual=True,
                class_weight="balanced",
            )
        elif self.base_estimator == "logistic":
            return LogisticRegression(
                max_iter=5000,
                random_state=self.random_state,
                class_weight="balanced",
                solver="lbfgs",
            )
        else:
            raise ValueError(f"Unknown estimator: {self.base_estimator}")

    def _remove_correlated_features(self, X, feature_names, verbose=True):
        """
        Remove highly correlated features before RFE.

        Returns mask of features to keep.
        """
        if verbose:
            print(
                f"\n=== Removing Correlated Features (threshold={self.correlation_threshold}) ==="
            )

        n_features = X.shape[1]

        # Handle constant features
        std = np.std(X, axis=0)
        constant_mask = std > 1e-10

        if not np.all(constant_mask):
            if verbose:
                print(f"  Removing {np.sum(~constant_mask)} constant features")
            X_filtered = X[:, constant_mask]
            filtered_names = [
                feature_names[i] for i in range(n_features) if constant_mask[i]
            ]
        else:
            X_filtered = X
            filtered_names = feature_names.copy()

        # Compute correlation matrix
        n_filtered = X_filtered.shape[1]

        if n_filtered < 2:
            return constant_mask, filtered_names

        # Use numpy correlation with handling for numerical issues
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr_matrix = np.corrcoef(X_filtered, rowvar=False)

        # Replace NaN with 0
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        # Find features to remove
        to_remove = set()
        for i in range(n_filtered):
            if i in to_remove:
                continue
            for j in range(i + 1, n_filtered):
                if j in to_remove:
                    continue
                if abs(corr_matrix[i, j]) > self.correlation_threshold:
                    to_remove.add(j)

        # Create final mask
        keep_indices = [i for i in range(n_filtered) if i not in to_remove]
        final_names = [filtered_names[i] for i in keep_indices]

        # Create mask relative to original features
        final_mask = np.zeros(n_features, dtype=bool)
        original_indices = np.where(constant_mask)[0]
        for idx in keep_indices:
            final_mask[original_indices[idx]] = True

        if verbose:
            print(f"  Removed {len(to_remove)} correlated features")
            print(f"  Remaining: {len(final_names)} features")

        return final_mask, final_names

    def fit(self, X, y, feature_names=None, verbose=True):
        """
        Fit RFE feature selector.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels
            feature_names: List of feature names
            verbose: Print progress

        Returns:
            self
        """
        if verbose:
            print("\n" + "=" * 60)
            print("  Recursive Feature Elimination (RFE)")
            print("=" * 60)

        n_samples, n_features = X.shape

        # Create default feature names if not provided
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        feature_names = list(feature_names)

        # Step 1: Remove correlated features
        corr_mask, filtered_names = self._remove_correlated_features(
            X, feature_names, verbose
        )
        X_filtered = X[:, corr_mask]

        # Step 2: Scale features for RFE
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_filtered)

        # Step 3: Run RFECV
        if verbose:
            print(f"\n=== Running RFECV ===")
            print(f"  Estimator: {self.base_estimator}")
            print(f"  CV folds: {self.cv_folds}")
            print(f"  Min features: {self.min_features}")

        estimator = self._create_estimator()

        # Determine max_features
        max_feat = self.max_features or X_scaled.shape[1]
        max_feat = min(max_feat, X_scaled.shape[1])

        # Use RFECV for automatic feature count selection
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )

        self.selector_ = RFECV(
            estimator=estimator,
            step=self.step,
            cv=cv,
            scoring="accuracy",
            min_features_to_select=self.min_features,
            n_jobs=-1,
        )

        try:
            self.selector_.fit(X_scaled, y)
        except Exception as e:
            if verbose:
                print(f"  RFECV failed: {e}")
                print("  Falling back to RFE with fixed feature count")

            # Fallback to RFE
            self.selector_ = RFE(
                estimator=estimator,
                n_features_to_select=self.min_features,
                step=self.step,
            )
            self.selector_.fit(X_scaled, y)

        # Store CV scores if available
        if hasattr(self.selector_, "cv_results_"):
            self.cv_scores_ = self.selector_.cv_results_["mean_test_score"]
        elif hasattr(self.selector_, "grid_scores_"):
            self.cv_scores_ = self.selector_.grid_scores_

        # Get selected features (relative to filtered features)
        rfe_mask = self.selector_.support_
        rfe_ranking = self.selector_.ranking_

        # Create final mask relative to original features
        self.feature_mask_ = np.zeros(n_features, dtype=bool)
        self.feature_ranking_ = np.full(n_features, n_features + 1)

        filtered_indices = np.where(corr_mask)[0]
        for i, orig_idx in enumerate(filtered_indices):
            if rfe_mask[i]:
                self.feature_mask_[orig_idx] = True
            self.feature_ranking_[orig_idx] = rfe_ranking[i]

        self.n_features_selected_ = self.feature_mask_.sum()
        self.selected_feature_names_ = [
            feature_names[i] for i in range(n_features) if self.feature_mask_[i]
        ]

        if verbose:
            print(f"\n=== RFE Results ===")
            print(f"  Selected {self.n_features_selected_} features")
            print(f"  Features: {self.selected_feature_names_}")
            if self.cv_scores_ is not None and len(self.cv_scores_) > 0:
                print(f"  Best CV accuracy: {np.max(self.cv_scores_):.4f}")

        return self

    def transform(self, X):
        """
        Transform X to selected features.

        Args:
            X: Feature matrix

        Returns:
            X_selected: Matrix with only selected features
        """
        if self.feature_mask_ is None:
            raise ValueError("Selector not fitted. Call fit() first.")

        return X[:, self.feature_mask_]

    def fit_transform(self, X, y, feature_names=None, verbose=True):
        """Fit and transform in one step."""
        self.fit(X, y, feature_names, verbose)
        return self.transform(X)

    def get_feature_importance(self, feature_names=None):
        """
        Get feature importance ranking.

        Returns:
            DataFrame with feature names and rankings
        """
        if self.feature_ranking_ is None:
            raise ValueError("Selector not fitted. Call fit() first.")

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.feature_ranking_))]

        df = pd.DataFrame(
            {
                "feature": feature_names,
                "ranking": self.feature_ranking_,
                "selected": self.feature_mask_,
            }
        )

        return df.sort_values("ranking")

    def save(self, filepath):
        """Save selector state to file."""
        state = {
            "feature_mask": self.feature_mask_.tolist()
            if self.feature_mask_ is not None
            else None,
            "feature_ranking": self.feature_ranking_.tolist()
            if self.feature_ranking_ is not None
            else None,
            "n_features_selected": self.n_features_selected_,
            "selected_feature_names": self.selected_feature_names_,
            "config": {
                "base_estimator": self.base_estimator,
                "min_features": self.min_features,
                "max_features": self.max_features,
                "cv_folds": self.cv_folds,
                "correlation_threshold": self.correlation_threshold,
            },
        }

        with open(filepath, "w") as f:
            json.dump(state, f, indent=2)

        print(f"Selector saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load selector state from file."""
        with open(filepath, "r") as f:
            state = json.load(f)

        config = state["config"]
        selector = cls(
            base_estimator=config["base_estimator"],
            min_features=config["min_features"],
            max_features=config["max_features"],
            cv_folds=config["cv_folds"],
            correlation_threshold=config["correlation_threshold"],
        )

        selector.feature_mask_ = (
            np.array(state["feature_mask"]) if state["feature_mask"] else None
        )
        selector.feature_ranking_ = (
            np.array(state["feature_ranking"]) if state["feature_ranking"] else None
        )
        selector.n_features_selected_ = state["n_features_selected"]
        selector.selected_feature_names_ = state["selected_feature_names"]

        print(f"Selector loaded from {filepath}")
        return selector


def quick_rfe_selection(X, y, feature_names, n_features=15, verbose=True):
    """
    Quick RFE selection with default parameters.

    Args:
        X: Feature matrix
        y: Labels
        feature_names: List of feature names
        n_features: Number of features to select
        verbose: Print progress

    Returns:
        X_selected, selected_names, selector
    """
    selector = RFEFeatureSelector(
        base_estimator="linear_svc",
        min_features=n_features,
        max_features=n_features + 5,
        cv_folds=3,
        correlation_threshold=0.9,
    )

    X_selected = selector.fit_transform(X, y, feature_names, verbose)

    return X_selected, selector.selected_feature_names_, selector


if __name__ == "__main__":
    # Test with NSL-KDD data
    from nsl_kdd_data import prepare_nsl_kdd_data

    print("Loading NSL-KDD data...")
    data = prepare_nsl_kdd_data(
        data_dir="data/raw/kdd",
        max_train_samples=10000,
        balance_method="undersample",
        scale_to_pi=False,  # RFE works better with [0,1] scaling
        verbose=True,
    )

    print("\nRunning RFE feature selection...")
    selector = RFEFeatureSelector(min_features=15, max_features=25, cv_folds=3)

    X_selected = selector.fit_transform(
        data["X_train"], data["y_train"], data["feature_names"]
    )

    print(f"\nSelected {X_selected.shape[1]} features")
    print("Feature importance:")
    print(selector.get_feature_importance(data["feature_names"]).head(20))

    # Save selector
    selector.save("rfe_selector.json")
