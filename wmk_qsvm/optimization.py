"""
Kernel Weight Optimization for WMK-QSVM

ENHANCED VERSION with:
1. CMA-ES optimization for kernel parameters
2. Cross-validation based tuning
3. Per-class weight optimization
4. Improved evolutionary search

This module provides:
- Grid search optimization
- Evolutionary optimization (CMA-ES / Simple GA)
- Kernel parameter optimization
- Cross-validation-based weight learning
"""

import numpy as np
from typing import List, Tuple, Dict, Callable, Optional, Any
from sklearn.svm import SVC
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
import warnings

from .utils import softmax, compute_sample_weights, compute_class_weighted_C


def grid_search_weights(
    n_kernels: int,
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    step_size: float = 0.1,
    C: float = 1.0,
    C_pos: float = None,
    C_neg: float = None,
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
        C: SVM regularization parameter (base)
        C_pos: Positive class penalty (if None, auto-compute)
        C_neg: Negative class penalty (if None, auto-compute)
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

    # Compute sample weights for class-weighted SVM
    if class_weighted:
        if C_pos is not None and C_neg is not None:
            sample_weights = np.where(y_train == 1, C_pos, C_neg)
        else:
            sample_weights = compute_sample_weights(y_train, C)
    else:
        sample_weights = None

    for i, weights in enumerate(all_combinations):
        weights = np.array(weights)

        # Combine kernels
        K_train = sum(
            w * kernel_matrices_train[k] for w, k in zip(weights, kernel_order)
        )
        K_val = sum(w * kernel_matrices_val[k] for w, k in zip(weights, kernel_order))

        # Ensure valid kernel matrices
        K_train = _regularize_kernel(K_train)
        K_val = np.nan_to_num(K_val, nan=0.0, posinf=1.0, neginf=0.0)

        # Train SVM with precomputed kernel
        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_train, y_train, sample_weight=sample_weights)

            # Predict on validation
            y_pred = svm.predict(K_val)

            # Compute metric
            score = _compute_score(y_val, y_pred, metric)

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


def _compute_score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    """Compute classification metric."""
    if metric == "f1_macro":
        return f1_score(y_true, y_pred, average="macro", zero_division=0)
    elif metric == "f1_weighted":
        return f1_score(y_true, y_pred, average="weighted", zero_division=0)
    elif metric == "f1_binary":
        return f1_score(y_true, y_pred, average="binary", zero_division=0, pos_label=1)
    else:
        return balanced_accuracy_score(y_true, y_pred)


def _regularize_kernel(K: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """Regularize kernel matrix."""
    K = np.nan_to_num(K, nan=0.0, posinf=1.0, neginf=0.0)
    K = K + reg * np.eye(K.shape[0])
    K = (K + K.T) / 2
    return K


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
    C_pos: float = None,
    C_neg: float = None,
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
        C_pos: Positive class penalty (if None, auto-compute)
        C_neg: Negative class penalty (if None, auto-compute)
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
    if class_weighted:
        if C_pos is not None and C_neg is not None:
            sample_weights = np.where(y_train == 1, C_pos, C_neg)
        else:
            sample_weights = compute_sample_weights(y_train, C)
    else:
        sample_weights = None

    def evaluate_weights(weights: np.ndarray) -> float:
        """Evaluate fitness of weight vector."""
        # Ensure weights are valid (non-negative, sum to 1)
        weights = softmax(weights)

        # Combine kernels
        K_train = sum(
            w * kernel_matrices_train[k] for w, k in zip(weights, kernel_order)
        )
        K_val = sum(w * kernel_matrices_val[k] for w, k in zip(weights, kernel_order))

        # Regularize
        K_train = _regularize_kernel(K_train)
        K_val = np.nan_to_num(K_val, nan=0.0, posinf=1.0, neginf=0.0)

        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_train, y_train, sample_weight=sample_weights)
            y_pred = svm.predict(K_val)

            return _compute_score(y_val, y_pred, metric)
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


def cmaes_optimize_weights(
    n_kernels: int,
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    n_iterations: int = 100,
    C: float = 1.0,
    C_pos: float = None,
    C_neg: float = None,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, Dict]:
    """
    CMA-ES optimization for kernel weights.
    
    Uses Covariance Matrix Adaptation Evolution Strategy for more efficient
    optimization than simple evolutionary search.

    Args:
        n_kernels: Number of kernels
        kernel_matrices_train: Dict of training kernel matrices
        kernel_matrices_val: Dict of validation kernel matrices  
        y_train: Training labels
        y_val: Validation labels
        kernel_order: Order of kernel types
        n_iterations: Maximum iterations
        C: SVM regularization parameter
        C_pos: Positive class penalty
        C_neg: Negative class penalty
        class_weighted: Use class-weighted SVM
        metric: Optimization metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Tuple of (best weights, best score, optimization info)
    """
    if verbose:
        print(f"\n=== CMA-ES Weight Optimization ===")
        print(f"  Kernels: {kernel_order}")
        print(f"  Max iterations: {n_iterations}")

    # Sample weights for class-weighted SVM
    if class_weighted:
        if C_pos is not None and C_neg is not None:
            sample_weights = np.where(y_train == 1, C_pos, C_neg)
        else:
            sample_weights = compute_sample_weights(y_train, C)
    else:
        sample_weights = None

    def objective(x):
        """Objective to minimize (negative score)."""
        weights = softmax(x)
        
        K_train = sum(
            w * kernel_matrices_train[k] for w, k in zip(weights, kernel_order)
        )
        K_val = sum(w * kernel_matrices_val[k] for w, k in zip(weights, kernel_order))

        K_train = _regularize_kernel(K_train)
        K_val = np.nan_to_num(K_val, nan=0.0, posinf=1.0, neginf=0.0)

        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_train, y_train, sample_weight=sample_weights)
            y_pred = svm.predict(K_val)
            score = _compute_score(y_val, y_pred, metric)
            return -score  # Minimize negative score
        except:
            return 0.0  # Return 0 (worst case) on failure

    # Try to use cma package, fall back to scipy
    try:
        import cma
        
        x0 = np.zeros(n_kernels)
        sigma0 = 0.5
        
        options = {
            'maxiter': n_iterations,
            'seed': random_state,
            'verbose': -1 if not verbose else 0,
            'bounds': [[-3] * n_kernels, [3] * n_kernels]
        }
        
        es = cma.CMAEvolutionStrategy(x0, sigma0, options)
        es.optimize(objective)
        
        best_x = es.result.xbest
        best_weights = softmax(best_x)
        best_score = -es.result.fbest
        
        history = [{"iteration": i, "best_score": -f} for i, f in enumerate(es.result.allhistory)]
        
    except ImportError:
        # Fall back to scipy's differential evolution
        from scipy.optimize import differential_evolution
        
        if verbose:
            print("  CMA package not available, using differential evolution")
        
        bounds = [(-3, 3)] * n_kernels
        
        result = differential_evolution(
            objective,
            bounds,
            maxiter=n_iterations,
            seed=random_state,
            polish=True,
            workers=1
        )
        
        best_x = result.x
        best_weights = softmax(best_x)
        best_score = -result.fun
        history = [{"final_score": best_score}]

    if verbose:
        print(f"\n  Best weights: {best_weights}")
        print(f"  Best {metric}: {best_score:.4f}")

    return best_weights, best_score, {"history": history}


def cross_validation_optimize(
    kernel_matrices: Dict[str, np.ndarray],
    y: np.ndarray,
    kernel_order: List[str],
    n_folds: int = 5,
    C: float = 1.0,
    C_pos: float = None,
    C_neg: float = None,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    optimization_method: str = "grid",
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Optimize kernel weights using stratified cross-validation.
    
    This provides more robust weight estimation by averaging across folds.

    Args:
        kernel_matrices: Dict of kernel matrices (full data)
        y: Labels for all samples
        kernel_order: Order of kernel types
        n_folds: Number of CV folds
        C: SVM regularization parameter
        C_pos: Positive class penalty
        C_neg: Negative class penalty
        class_weighted: Use class-weighted SVM
        metric: Optimization metric
        optimization_method: 'grid', 'evolutionary', or 'cmaes'
        random_state: Random seed
        verbose: Print progress

    Returns:
        Tuple of (best weights averaged across folds, mean score, fold info)
    """
    if verbose:
        print(f"\n=== Cross-Validation Weight Optimization ===")
        print(f"  Folds: {n_folds}")
        print(f"  Method: {optimization_method}")

    n_kernels = len(kernel_order)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    fold_weights = []
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        if verbose:
            print(f"\n  Fold {fold + 1}/{n_folds}")

        # Extract fold kernel matrices
        K_train_fold = {k: K[np.ix_(train_idx, train_idx)] for k, K in kernel_matrices.items()}
        K_val_fold = {k: K[np.ix_(val_idx, train_idx)] for k, K in kernel_matrices.items()}
        
        y_train = y[train_idx]
        y_val = y[val_idx]

        # Optimize weights for this fold
        if optimization_method == "grid":
            weights, score, _ = grid_search_weights(
                n_kernels, K_train_fold, K_val_fold, y_train, y_val, kernel_order,
                C=C, C_pos=C_pos, C_neg=C_neg, class_weighted=class_weighted,
                metric=metric, verbose=False
            )
        elif optimization_method == "cmaes":
            weights, score, _ = cmaes_optimize_weights(
                n_kernels, K_train_fold, K_val_fold, y_train, y_val, kernel_order,
                C=C, C_pos=C_pos, C_neg=C_neg, class_weighted=class_weighted,
                metric=metric, random_state=random_state + fold, verbose=False
            )
        else:
            weights, score, _ = evolutionary_search_weights(
                n_kernels, K_train_fold, K_val_fold, y_train, y_val, kernel_order,
                C=C, C_pos=C_pos, C_neg=C_neg, class_weighted=class_weighted,
                metric=metric, random_state=random_state + fold, verbose=False
            )

        fold_weights.append(weights)
        fold_scores.append(score)

        if verbose:
            print(f"    Weights: {weights}")
            print(f"    {metric}: {score:.4f}")

    # Average weights across folds
    best_weights = np.mean(fold_weights, axis=0)
    best_weights = best_weights / best_weights.sum()  # Renormalize
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)

    if verbose:
        print(f"\n  Average weights: {best_weights}")
        print(f"  Mean {metric}: {mean_score:.4f} ± {std_score:.4f}")

    return best_weights, mean_score, {
        "fold_weights": fold_weights,
        "fold_scores": fold_scores,
        "std_score": std_score
    }


def optimize_kernel_weights(
    kernel_matrices_train: Dict[str, np.ndarray],
    kernel_matrices_val: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    kernel_order: List[str],
    method: str = "auto",
    C: float = 1.0,
    C_pos: float = None,
    C_neg: float = None,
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
        method: 'grid', 'evolutionary', 'cmaes', or 'auto'
        C: SVM regularization parameter
        C_pos: Positive class penalty
        C_neg: Negative class penalty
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
        if n_kernels <= 3:
            method = "grid"
        elif n_kernels <= 5:
            method = "evolutionary"
        else:
            method = "cmaes"

    if method == "grid":
        return grid_search_weights(
            n_kernels,
            kernel_matrices_train,
            kernel_matrices_val,
            y_train,
            y_val,
            kernel_order,
            C=C,
            C_pos=C_pos,
            C_neg=C_neg,
            class_weighted=class_weighted,
            metric=metric,
            verbose=verbose,
            **kwargs,
        )
    elif method == "cmaes":
        return cmaes_optimize_weights(
            n_kernels,
            kernel_matrices_train,
            kernel_matrices_val,
            y_train,
            y_val,
            kernel_order,
            C=C,
            C_pos=C_pos,
            C_neg=C_neg,
            class_weighted=class_weighted,
            metric=metric,
            random_state=random_state,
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
            C_pos=C_pos,
            C_neg=C_neg,
            class_weighted=class_weighted,
            metric=metric,
            random_state=random_state,
            verbose=verbose,
            **kwargs,
        )


def optimize_kernel_parameters(
    kernel_manager,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_iterations: int = 50,
    C: float = 1.0,
    class_weighted: bool = True,
    metric: str = "f1_macro",
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Optimize trainable kernel parameters using gradient-free optimization.
    
    This optimizes the θ parameters within each kernel's feature map
    to maximize classification performance.

    Args:
        kernel_manager: QuantumKernelManager instance
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        n_iterations: Number of optimization iterations
        C: SVM regularization
        class_weighted: Use class weighting
        metric: Optimization metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Dict of optimized parameters per kernel
    """
    if verbose:
        print(f"\n=== Kernel Parameter Optimization ===")
        print(f"  Total parameters: {kernel_manager.get_total_params()}")
        print(f"  Iterations: {n_iterations}")

    sample_weights = compute_sample_weights(y_train, C) if class_weighted else None
    kernel_order = kernel_manager.get_kernel_names()
    
    # Get initial parameters
    initial_params = kernel_manager.get_all_params()
    
    # Flatten all parameters for optimization
    all_params = np.concatenate([initial_params[k] for k in kernel_order])
    
    # Track parameter sizes for reconstruction
    param_sizes = {k: len(initial_params[k]) for k in kernel_order}

    best_score = -np.inf
    best_params = all_params.copy()

    def evaluate(params):
        """Evaluate current parameters."""
        # Reconstruct per-kernel params
        idx = 0
        for k in kernel_order:
            size = param_sizes[k]
            kernel_manager.kernels[k].set_params(params[idx:idx+size])
            idx += size

        # Recompute kernel matrices
        K_train = kernel_manager.compute_all_kernel_matrices(X_train, verbose=False)
        K_val = {}
        for k in kernel_order:
            K_v = kernel_manager.kernels[k].compute_kernel_matrix(X_val, X_train, verbose=False)
            diag_mean = np.mean(np.diag(K_train[k]))
            if diag_mean > 1e-10:
                K_v = K_v / diag_mean
            K_val[k] = K_v

        # Combine with equal weights
        weights = np.ones(len(kernel_order)) / len(kernel_order)
        K_combined_train = sum(w * K_train[k] for w, k in zip(weights, kernel_order))
        K_combined_val = sum(w * K_val[k] for w, k in zip(weights, kernel_order))

        K_combined_train = _regularize_kernel(K_combined_train)
        K_combined_val = np.nan_to_num(K_combined_val, nan=0.0, posinf=1.0, neginf=0.0)

        try:
            svm = SVC(kernel="precomputed", C=C)
            svm.fit(K_combined_train, y_train, sample_weight=sample_weights)
            y_pred = svm.predict(K_combined_val)
            return _compute_score(y_val, y_pred, metric)
        except:
            return 0.0

    # Simple evolutionary optimization
    np.random.seed(random_state)
    population_size = 10
    population = [all_params + np.random.randn(len(all_params)) * 0.1 
                  for _ in range(population_size)]
    
    for iteration in range(n_iterations):
        # Evaluate population
        scores = [evaluate(ind) for ind in population]
        
        # Track best
        best_idx = np.argmax(scores)
        if scores[best_idx] > best_score:
            best_score = scores[best_idx]
            best_params = population[best_idx].copy()

        if verbose and iteration % 10 == 0:
            print(f"  Iter {iteration}: best {metric} = {best_score:.4f}")

        # Generate new population
        elite = population[best_idx].copy()
        new_population = [elite]
        
        for _ in range(population_size - 1):
            if np.random.random() < 0.7:
                # Mutation from elite
                child = elite + np.random.randn(len(elite)) * 0.1 * (1 - iteration/n_iterations)
            else:
                # Random individual
                child = all_params + np.random.randn(len(all_params)) * 0.5
            new_population.append(child)
        
        population = new_population

    # Set best parameters
    idx = 0
    optimized_params = {}
    for k in kernel_order:
        size = param_sizes[k]
        optimized_params[k] = best_params[idx:idx+size]
        kernel_manager.kernels[k].set_params(best_params[idx:idx+size])
        idx += size

    if verbose:
        print(f"\n  Final best {metric}: {best_score:.4f}")

    return optimized_params
