"""
Kernel Weight Optimization for WMK-QSVM

This module provides:
- Grid search optimization
- Evolutionary optimization (CMA-ES / Simple GA)
- Validation-based weight learning
"""

import numpy as np
from typing import List, Tuple, Dict, Callable, Optional
from sklearn.svm import SVC
from sklearn.metrics import f1_score, balanced_accuracy_score
import warnings

from .utils import softmax, compute_sample_weights


def grid_search_weights(
    n_kernels: int,
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    step_size: float = 0.1,
    C: float = 1.0,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    verbose: bool = True,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Grid search optimization for kernel weights.

    Best for n_kernels <= 3 due to exponential search space.

    Args:
        n_kernels: Number of kernels
        kernel_matrices_train: Dict of training kernel matrices
        kernel_matrices_val: Dict of validation kernel matrices
        y_train: Training labels
        y_val: Validation labels
        kernel_order: Order of kernel types
        step_size: Grid step size (e.g., 0.1)
        C: SVM regularization parameter
        class_weighted: Use class-weighted SVM
        metric: Optimization metric ('f1_macro', 'f1_weighted', 'balanced_accuracy')
        verbose: Print progress

    Returns:
        Tuple of (best weights, best score, search history)
    """
    if verbose:
        print(f"\n=== Grid Search Weight Optimization ===")
        print(f"  Kernels: {kernel_order}")
        print(f"  Step size: {step_size}")

    # Generate weight combinations that sum to 1
    steps = int(1.0 / step_size) + 1
    weight_values = np.linspace(0, 1, steps)

    # Generate all combinations
    from itertools import product

    all_combinations = []
    for combo in product(weight_values, repeat=n_kernels):
        if abs(sum(combo) - 1.0) < 1e-6:  # Must sum to 1
            all_combinations.append(combo)

    if verbose:
        print(f"  Testing {len(all_combinations)} weight combinations...")

    best_weights = None
    best_score = -np.inf
    history = []

    # Sample weights for class-weighted SVM
    sample_weights = compute_sample_weights(y_train, C) if class_weighted else None

    for i, weights in enumerate(all_combinations):
        weights = np.array(weights)

        # Combine kernels
        K_train = sum(
            w * kernel_matrices_train[k] for w, k in zip(weights, kernel_order)
        )
        K_val = sum(w * kernel_matrices_val[k] for w, k in zip(weights, kernel_order))

        # Train SVM with precomputed kernel
        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_train, y_train, sample_weight=sample_weights)

            # Predict on validation
            y_pred = svm.predict(K_val)

            # Compute metric
            if metric == "f1_macro":
                score = f1_score(y_val, y_pred, average="macro", zero_division=0)
            elif metric == "f1_weighted":
                score = f1_score(y_val, y_pred, average="weighted", zero_division=0)
            else:
                score = balanced_accuracy_score(y_val, y_pred)

            history.append({"weights": weights.tolist(), "score": score})

            if score > best_score:
                best_score = score
                best_weights = weights.copy()

        except Exception as e:
            if verbose:
                print(f"  Warning: Failed for weights {weights}: {e}")

    if verbose:
        print(f"\n  Best weights: {best_weights}")
        print(f"  Best {metric}: {best_score:.4f}")

    return best_weights, best_score, {"history": history}


def evolutionary_search_weights(
    n_kernels: int,
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    n_generations: int = 50,
    population_size: int = 20,
    C: float = 1.0,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Evolutionary optimization for kernel weights using a simple GA.

    Better than grid search for n_kernels > 3.

    Args:
        n_kernels: Number of kernels
        kernel_matrices_train: Dict of training kernel matrices
        kernel_matrices_val: Dict of validation kernel matrices
        y_train: Training labels
        y_val: Validation labels
        kernel_order: Order of kernel types
        n_generations: Number of generations
        population_size: Population size
        C: SVM regularization parameter
        class_weighted: Use class-weighted SVM
        metric: Optimization metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Tuple of (best weights, best score, evolution history)
    """
    np.random.seed(random_state)

    if verbose:
        print(f"\n=== Evolutionary Weight Optimization ===")
        print(f"  Kernels: {kernel_order}")
        print(f"  Generations: {n_generations}, Population: {population_size}")

    # Sample weights for class-weighted SVM
    sample_weights = compute_sample_weights(y_train, C) if class_weighted else None

    def evaluate_weights(weights: np.ndarray) -> float:
        """Evaluate fitness of weight vector."""
        # Ensure weights are valid (non-negative, sum to 1)
        weights = softmax(weights)

        # Combine kernels
        K_train = sum(
            w * kernel_matrices_train[k] for w, k in zip(weights, kernel_order)
        )
        K_val = sum(w * kernel_matrices_val[k] for w, k in zip(weights, kernel_order))

        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_train, y_train, sample_weight=sample_weights)
            y_pred = svm.predict(K_val)

            if metric == "f1_macro":
                return f1_score(y_val, y_pred, average="macro", zero_division=0)
            elif metric == "f1_weighted":
                return f1_score(y_val, y_pred, average="weighted", zero_division=0)
            else:
                return balanced_accuracy_score(y_val, y_pred)
        except:
            return 0.0

    # Initialize population (in log-space for softmax)
    population = np.random.randn(population_size, n_kernels)

    best_weights = None
    best_score = -np.inf
    history = []

    for gen in range(n_generations):
        # Evaluate fitness
        fitness = np.array([evaluate_weights(ind) for ind in population])

        # Track best
        gen_best_idx = np.argmax(fitness)
        gen_best_score = fitness[gen_best_idx]
        gen_best_weights = softmax(population[gen_best_idx])

        if gen_best_score > best_score:
            best_score = gen_best_score
            best_weights = gen_best_weights.copy()

        history.append(
            {
                "generation": gen,
                "best_score": gen_best_score,
                "mean_score": np.mean(fitness),
                "best_weights": gen_best_weights.tolist(),
            }
        )

        if verbose and gen % 10 == 0:
            print(
                f"  Gen {gen}: best={gen_best_score:.4f}, "
                f"mean={np.mean(fitness):.4f}, weights={gen_best_weights}"
            )

        # Selection (tournament)
        new_population = []
        elite_count = max(1, population_size // 5)

        # Elitism - keep best individuals
        elite_indices = np.argsort(fitness)[-elite_count:]
        for idx in elite_indices:
            new_population.append(population[idx].copy())

        # Tournament selection and crossover
        while len(new_population) < population_size:
            # Select parents via tournament
            t1, t2 = np.random.choice(population_size, 2, replace=False)
            parent1 = population[t1] if fitness[t1] > fitness[t2] else population[t2]

            t1, t2 = np.random.choice(population_size, 2, replace=False)
            parent2 = population[t1] if fitness[t1] > fitness[t2] else population[t2]

            # Crossover
            if np.random.random() < 0.8:
                alpha = np.random.random()
                child = alpha * parent1 + (1 - alpha) * parent2
            else:
                child = parent1.copy()

            # Mutation
            if np.random.random() < 0.3:
                mutation = np.random.randn(n_kernels) * 0.5
                child = child + mutation

            new_population.append(child)

        population = np.array(new_population)

    if verbose:
        print(f"\n  Final best weights: {best_weights}")
        print(f"  Final best {metric}: {best_score:.4f}")

    return best_weights, best_score, {"history": history}


def optimize_kernel_weights(
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    method: str = "auto",
    C: float = 1.0,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    random_state: int = 42,
    verbose: bool = True,
    **kwargs,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Optimize kernel weights using the specified method.

    Args:
        kernel_matrices_train: Dict of training kernel matrices
        kernel_matrices_val: Dict of validation kernel matrices
        y_train: Training labels
        y_val: Validation labels
        kernel_order: Order of kernel types
        method: 'grid', 'evolutionary', or 'auto'
        C: SVM regularization parameter
        class_weighted: Use class-weighted SVM
        metric: Optimization metric
        random_state: Random seed
        verbose: Print progress
        **kwargs: Additional arguments for specific method

    Returns:
        Tuple of (best weights, best score, optimization info)
    """
    n_kernels = len(kernel_order)

    # Auto-select method based on number of kernels
    if method == "auto":
        method = "grid" if n_kernels <= 3 else "evolutionary"

    if method == "grid":
        return grid_search_weights(
            n_kernels,
            kernel_matrices_train,
            kernel_matrices_val,
            y_train,
            y_val,
            kernel_order,
            C=C,
            class_weighted=class_weighted,
            metric=metric,
            verbose=verbose,
            **kwargs,
        )
    else:
        return evolutionary_search_weights(
            n_kernels,
            kernel_matrices_train,
            kernel_matrices_val,
            y_train,
            y_val,
            kernel_order,
            C=C,
            class_weighted=class_weighted,
            metric=metric,
            random_state=random_state,
            verbose=verbose,
            **kwargs,
        )
