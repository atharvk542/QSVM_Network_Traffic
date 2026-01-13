"""
Curriculum Learning Module for LS-QSVM

This module implements:
1. Difficulty-based curriculum (Normal vs DoS → add Probe → add R2L → add U2R)
2. Parameter transfer between stages
3. Validation monitoring and early stopping
4. Progressive training schedule
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
import time
import copy
import json


@dataclass
class CurriculumStage:
    """Represents a curriculum learning stage."""

    name: str
    attack_categories: List[str]
    X: np.ndarray = None
    y: np.ndarray = None
    max_iterations: int = 50
    convergence_threshold: float = 1e-4

    # Results
    model_params: Dict[str, Any] = field(default_factory=dict)
    train_accuracy: float = 0.0
    val_accuracy: float = 0.0
    training_time: float = 0.0
    converged_at: int = -1


class CurriculumLearner:
    """
    Curriculum Learning trainer for LS-QSVM.

    Implements difficulty-based curriculum:
    1. Stage 1: Normal vs DoS (easiest attacks)
    2. Stage 2: Add Probe attacks
    3. Stage 3: Add R2L attacks
    4. Stage 4: Add U2R attacks (full dataset)

    Features:
    - Parameter transfer between stages
    - Early stopping based on validation accuracy
    - Progress monitoring and logging
    """

    # Attack categories by difficulty (easiest to hardest)
    ATTACK_CATEGORIES = {
        "dos": [
            "neptune",
            "smurf",
            "pod",
            "teardrop",
            "land",
            "back",
            "apache2",
            "udpstorm",
            "processtable",
            "mailbomb",
        ],
        "probe": ["portsweep", "ipsweep", "nmap", "satan", "mscan", "saint"],
        "r2l": [
            "warezclient",
            "guess_passwd",
            "warezmaster",
            "imap",
            "ftp_write",
            "multihop",
            "phf",
            "spy",
            "sendmail",
            "named",
            "snmpgetattack",
            "snmpguess",
            "xlock",
            "xsnoop",
            "worm",
            "httptunnel",
        ],
        "u2r": [
            "buffer_overflow",
            "rootkit",
            "loadmodule",
            "perl",
            "sqlattack",
            "xterm",
            "ps",
        ],
    }

    # Default curriculum schedule
    DEFAULT_CURRICULUM = [
        ("Stage 1: Normal vs DoS", ["normal", "dos"], 50),
        ("Stage 2: + Probe", ["normal", "dos", "probe"], 30),
        ("Stage 3: + R2L", ["normal", "dos", "probe", "r2l"], 30),
        (
            "Stage 4: Full (+ U2R)",
            ["normal", "dos", "probe", "r2l", "u2r", "unknown_attack"],
            20,
        ),
    ]

    def __init__(
        self,
        model_factory: Callable,
        kernel_factory: Callable,
        val_split: float = 0.2,
        patience: int = 5,
        min_improvement: float = 0.001,
        verbose: bool = True,
    ):
        """
        Initialize Curriculum Learner.

        Args:
            model_factory: Function() -> LS-QSVM model instance
            kernel_factory: Function(n_qubits, **kwargs) -> Quantum kernel instance
            val_split: Fraction of data for validation
            patience: Early stopping patience
            min_improvement: Minimum improvement for early stopping
            verbose: Print progress
        """
        self.model_factory = model_factory
        self.kernel_factory = kernel_factory
        self.val_split = val_split
        self.patience = patience
        self.min_improvement = min_improvement
        self.verbose = verbose

        # State
        self.stages_: List[CurriculumStage] = []
        self.current_model_ = None
        self.current_kernel_ = None
        self.training_history_: List[Dict] = []
        self.final_model_params_ = None

    def _get_attack_category(self, label: str) -> str:
        """Map attack label to category."""
        label_lower = label.lower().strip()

        if label_lower == "normal":
            return "normal"

        for category, attacks in self.ATTACK_CATEGORIES.items():
            if label_lower in attacks:
                return category

        return "unknown_attack"

    def _prepare_stage_data(
        self, X: np.ndarray, y: np.ndarray, labels: np.ndarray, categories: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for a curriculum stage.

        Args:
            X: Full feature matrix
            y: Full binary labels
            labels: Full original labels
            categories: Categories to include in this stage

        Returns:
            X_stage, y_stage
        """
        # Map labels to categories
        attack_cats = np.array([self._get_attack_category(l) for l in labels])

        # Filter by categories
        mask = np.isin(attack_cats, categories)

        return X[mask], y[mask]

    def _split_data(
        self, X: np.ndarray, y: np.ndarray, stratify: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into training and validation sets."""
        from sklearn.model_selection import train_test_split

        return train_test_split(
            X,
            y,
            test_size=self.val_split,
            stratify=y if stratify else None,
            random_state=42,
        )

    def _train_stage(
        self,
        stage: CurriculumStage,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        previous_params: Optional[Dict] = None,
        kernel_kwargs: Dict = None,
    ) -> Dict:
        """
        Train a single curriculum stage.

        Args:
            stage: CurriculumStage object
            X_train, y_train: Training data
            X_val, y_val: Validation data
            previous_params: Parameters from previous stage (for transfer)
            kernel_kwargs: Additional kernel arguments

        Returns:
            Stage results dictionary
        """
        kernel_kwargs = kernel_kwargs or {}
        start_time = time.time()

        n_qubits = X_train.shape[1]

        if self.verbose:
            print(f"\n--- {stage.name} ---")
            print(
                f"  Training samples: {len(y_train)} (Normal: {np.sum(y_train == -1)}, Attack: {np.sum(y_train == 1)})"
            )
            print(f"  Validation samples: {len(y_val)}")

        # Create kernel
        self.current_kernel_ = self.kernel_factory(n_qubits=n_qubits, **kernel_kwargs)

        # Compute training kernel matrix
        if self.verbose:
            print("  Computing training kernel...")
        K_train = self.current_kernel_.build_kernel_matrix(X_train)

        # Create model
        self.current_model_ = self.model_factory()

        # Initialize with previous parameters if available (warm start)
        if previous_params and hasattr(self.current_model_, "warm_start"):
            self.current_model_.warm_start(previous_params)

        # Train model
        if self.verbose:
            print("  Training LS-QSVM...")
        self.current_model_.fit(K_train, y_train, verbose=self.verbose)
        # Save the actual training split used (for downstream evaluation)
        stage.X_train_used = X_train
        stage.y_train_used = y_train
        # Compute validation kernel
        if self.verbose:
            print("  Evaluating on validation set...")

        if hasattr(self.current_model_, "support_mask"):
            X_sv = X_train[self.current_model_.support_mask]
        else:
            X_sv = X_train

        K_val = self.current_kernel_.build_test_kernel_matrix(X_sv, X_val)

        # Predict
        y_pred_val = self.current_model_.predict(K_val)
        y_pred_train = self.current_model_.predict(
            K_train[
                np.ix_(
                    self.current_model_.support_mask
                    if hasattr(self.current_model_, "support_mask")
                    else np.arange(len(y_train)),
                    np.arange(len(y_train)),
                )
            ].T
        )

        # Compute accuracies
        train_acc = np.mean(y_pred_train == y_train)
        val_acc = np.mean(y_pred_val == y_val)

        elapsed = time.time() - start_time

        # Store results
        stage.train_accuracy = train_acc
        stage.val_accuracy = val_acc
        stage.training_time = elapsed

        # Extract model parameters for transfer
        stage.model_params = self._extract_model_params()

        if self.verbose:
            n_sv = getattr(self.current_model_, "n_support", len(y_train))
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Validation accuracy: {val_acc:.4f}")
            print(f"  Support vectors: {n_sv}")
            print(f"  Time: {elapsed:.1f}s")

        return {
            "stage": stage.name,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "n_samples": len(y_train),
            "n_support_vectors": getattr(
                self.current_model_, "n_support", len(y_train)
            ),
            "time": elapsed,
        }

    def _extract_model_params(self) -> Dict:
        """Extract model parameters for transfer learning."""
        params = {}

        if hasattr(self.current_model_, "alpha"):
            params["alpha"] = self.current_model_.alpha.copy()
        if hasattr(self.current_model_, "b"):
            params["b"] = self.current_model_.b
        if hasattr(self.current_model_, "gamma"):
            params["gamma"] = self.current_model_.gamma

        return params

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        labels: np.ndarray,
        curriculum: List[Tuple[str, List[str], int]] = None,
        kernel_kwargs: Dict = None,
        stage_caps: Dict[str, int] = None,
    ) -> Dict:
        """
        Run curriculum learning.

        Args:
            X: Full feature matrix (scaled)
            y: Full binary labels (-1/+1)
            labels: Original attack labels (for curriculum filtering)
            curriculum: Custom curriculum [(name, categories, iterations), ...]
            kernel_kwargs: Kernel configuration

        Returns:
            Training results dictionary
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Curriculum Learning")
            print("=" * 60)

        curriculum = curriculum or self.DEFAULT_CURRICULUM
        kernel_kwargs = kernel_kwargs or {}

        self.stages_ = []
        self.training_history_ = []
        previous_params = None

        total_start = time.time()

        for stage_name, categories, max_iter in curriculum:
            # Create stage
            stage = CurriculumStage(
                name=stage_name, attack_categories=categories, max_iterations=max_iter
            )

            # Prepare stage data
            X_stage, y_stage = self._prepare_stage_data(X, y, labels, categories)

            # Apply stage caps if provided
            if stage_caps and stage_name in stage_caps:
                cap = stage_caps[stage_name]
                if len(X_stage) > cap:
                    if self.verbose:
                        print(
                            f"  Applying stage cap for {stage_name}: {cap} (from {len(X_stage)})"
                        )
                    idx = np.random.choice(len(X_stage), cap, replace=False)
                    X_stage = X_stage[idx]
                    y_stage = y_stage[idx]

            if len(X_stage) < 10:
                if self.verbose:
                    print(f"\n--- {stage_name} ---")
                    print(f"  Skipping: insufficient data ({len(X_stage)} samples)")
                continue

            stage.X = X_stage
            stage.y = y_stage

            # Split into train/val
            try:
                X_train, X_val, y_train, y_val = self._split_data(X_stage, y_stage)
            except ValueError:
                # Not enough samples for stratified split
                if self.verbose:
                    print(f"  Warning: Using non-stratified split")
                X_train, X_val, y_train, y_val = self._split_data(
                    X_stage, y_stage, stratify=False
                )

            # Train stage
            results = self._train_stage(
                stage,
                X_train,
                y_train,
                X_val,
                y_val,
                previous_params=previous_params,
                kernel_kwargs=kernel_kwargs,
            )

            self.stages_.append(stage)
            self.training_history_.append(results)

            # Transfer parameters to next stage
            previous_params = stage.model_params

        # Store final model parameters
        if self.stages_:
            self.final_model_params_ = self.stages_[-1].model_params

        total_time = time.time() - total_start

        if self.verbose:
            print("\n" + "=" * 60)
            print("  Curriculum Learning Complete")
            print("=" * 60)
            print(f"\nTotal training time: {total_time:.1f}s")
            print("\nStage Summary:")
            for stage in self.stages_:
                print(f"  {stage.name}: Val Acc = {stage.val_accuracy:.4f}")

        return {
            "stages": self.training_history_,
            "total_time": total_time,
            "final_val_accuracy": self.stages_[-1].val_accuracy
            if self.stages_
            else 0.0,
        }

    def get_final_model(self):
        """Get the final trained model."""
        return self.current_model_

    def get_final_kernel(self):
        """Get the final kernel computer."""
        return self.current_kernel_

    def plot_curriculum_progress(self, save_path: str = None):
        """Plot curriculum learning progress."""
        import matplotlib.pyplot as plt

        if not self.training_history_:
            print("No training history to plot.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot accuracies
        stages = [h["stage"].replace("Stage ", "S") for h in self.training_history_]
        train_acc = [h["train_accuracy"] for h in self.training_history_]
        val_acc = [h["val_accuracy"] for h in self.training_history_]

        x = np.arange(len(stages))
        width = 0.35

        axes[0].bar(
            x - width / 2, train_acc, width, label="Train", color="blue", alpha=0.7
        )
        axes[0].bar(
            x + width / 2, val_acc, width, label="Validation", color="orange", alpha=0.7
        )
        axes[0].set_xlabel("Stage")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Accuracy per Curriculum Stage")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(stages, rotation=45)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1.1])

        # Plot sample sizes and training time
        n_samples = [h["n_samples"] for h in self.training_history_]
        times = [h["time"] for h in self.training_history_]

        ax2 = axes[1]
        ax3 = ax2.twinx()

        bars = ax2.bar(x, n_samples, color="green", alpha=0.7, label="Samples")
        line = ax3.plot(x, times, "r-o", linewidth=2, label="Time (s)")

        ax2.set_xlabel("Stage")
        ax2.set_ylabel("Number of Samples", color="green")
        ax3.set_ylabel("Training Time (s)", color="red")
        ax2.set_title("Data Size and Training Time")
        ax2.set_xticks(x)
        ax2.set_xticklabels(stages, rotation=45)

        # Combined legend
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax3.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Curriculum progress plot saved to {save_path}")

        plt.show()

    def save_results(self, filepath: str):
        """Save curriculum learning results."""
        results = {
            "stages": [
                {
                    "name": s.name,
                    "categories": s.attack_categories,
                    "train_accuracy": s.train_accuracy,
                    "val_accuracy": s.val_accuracy,
                    "training_time": s.training_time,
                    "n_samples": len(s.y) if s.y is not None else 0,
                }
                for s in self.stages_
            ],
            "history": self.training_history_,
        }

        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {filepath}")


class TemporalCurriculumLearner(CurriculumLearner):
    """
    Temporal-based curriculum learning.

    Trains on progressively larger portions of data
    (chronologically ordered).
    """

    def create_temporal_curriculum(self, n_stages: int = 4) -> List[Tuple[str, float]]:
        """
        Create temporal curriculum stages.

        Args:
            n_stages: Number of stages

        Returns:
            List of (name, fraction) tuples
        """
        fractions = np.linspace(1 / n_stages, 1.0, n_stages)

        return [
            (f"Stage {i + 1}: {frac * 100:.0f}% of data", frac)
            for i, frac in enumerate(fractions)
        ]

    def train_temporal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_stages: int = 4,
        kernel_kwargs: Dict = None,
    ) -> Dict:
        """
        Run temporal curriculum learning.

        Args:
            X: Feature matrix (assumed chronologically ordered)
            y: Labels
            n_stages: Number of temporal stages
            kernel_kwargs: Kernel configuration

        Returns:
            Training results
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Temporal Curriculum Learning")
            print("=" * 60)

        curriculum = self.create_temporal_curriculum(n_stages)
        kernel_kwargs = kernel_kwargs or {}

        self.stages_ = []
        self.training_history_ = []
        previous_params = None

        total_start = time.time()
        n_total = len(X)

        for stage_name, fraction in curriculum:
            # Get subset of data
            n_samples = int(n_total * fraction)
            X_stage = X[:n_samples]
            y_stage = y[:n_samples]

            # Create stage
            stage = CurriculumStage(
                name=stage_name,
                attack_categories=[],  # Not used for temporal
                X=X_stage,
                y=y_stage,
            )

            # Split
            X_train, X_val, y_train, y_val = self._split_data(X_stage, y_stage)

            # Train
            results = self._train_stage(
                stage,
                X_train,
                y_train,
                X_val,
                y_val,
                previous_params=previous_params,
                kernel_kwargs=kernel_kwargs,
            )

            self.stages_.append(stage)
            self.training_history_.append(results)
            previous_params = stage.model_params

        total_time = time.time() - total_start

        if self.verbose:
            print(f"\nTotal training time: {total_time:.1f}s")

        return {
            "stages": self.training_history_,
            "total_time": total_time,
            "final_val_accuracy": self.stages_[-1].val_accuracy
            if self.stages_
            else 0.0,
        }


if __name__ == "__main__":
    # Test curriculum learning with mock classes
    print("Testing Curriculum Learning...")

    class MockKernel:
        def __init__(self, n_qubits, **kwargs):
            self.n_qubits = n_qubits

        def build_kernel_matrix(self, X):
            return np.eye(len(X)) + 0.1 * np.random.randn(len(X), len(X))

        def build_test_kernel_matrix(self, X_sv, X_test):
            return np.random.randn(len(X_sv), len(X_test))

    class MockModel:
        def __init__(self):
            self.alpha = None
            self.b = 0
            self.n_support = 0
            self.support_mask = None

        def fit(self, K, y, verbose=False):
            self.alpha = np.random.randn(len(y))
            self.b = np.random.randn()
            self.n_support = max(10, len(y) // 10)
            self.support_mask = np.zeros(len(y), dtype=bool)
            self.support_mask[: self.n_support] = True
            return self

        def predict(self, K):
            return np.sign(np.random.randn(K.shape[1]))

    # Create mock data
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    X = np.random.randn(n_samples, n_features)
    y = np.random.choice([-1, 1], n_samples)

    # Create mock labels
    attack_types = [
        "normal",
        "neptune",
        "smurf",
        "portsweep",
        "ipsweep",
        "warezclient",
        "guess_passwd",
        "buffer_overflow",
        "rootkit",
    ]
    labels = np.random.choice(attack_types, n_samples)

    # Run curriculum learning
    learner = CurriculumLearner(
        model_factory=MockModel, kernel_factory=MockKernel, verbose=True
    )

    results = learner.train(X, y, labels)

    print("\n\nFinal Results:")
    print(f"  Stages completed: {len(results['stages'])}")
    print(f"  Final validation accuracy: {results['final_val_accuracy']:.4f}")
    print(f"  Total time: {results['total_time']:.1f}s")

    # Plot
    learner.plot_curriculum_progress("curriculum_test.png")
