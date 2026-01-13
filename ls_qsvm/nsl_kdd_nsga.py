"""
NSGA-II Quantum Circuit Architecture Search Module

This module implements:
1. Chromosome representation for quantum circuits
2. Multi-objective fitness function (accuracy vs complexity)
3. NSGA-II evolutionary algorithm
4. Pareto front visualization
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
from enum import Enum
import copy
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


class EntanglementPattern(Enum):
    """Available entanglement patterns."""

    LINEAR = "linear"  # i -> i+1
    CIRCULAR = "circular"  # i -> i+1, last -> first
    ALL_TO_ALL = "all"  # All pairs


class GateType(Enum):
    """Available rotation gate types per layer."""

    RY = "RY"
    RZ = "RZ"
    RX = "RX"
    RY_RZ = "RY-RZ"
    RX_RY = "RX-RY"
    RX_RZ = "RX-RZ"
    RX_RY_RZ = "RX-RY-RZ"


@dataclass
class CircuitChromosome:
    """
    Chromosome representing a quantum circuit architecture.

    Attributes:
        num_layers: Number of variational layers (1-6)
        entanglement: Entanglement pattern
        gate_types: Gate types for each layer
        fitness_accuracy: Validation accuracy (maximize)
        fitness_complexity: Circuit complexity (minimize)
        rank: Pareto rank (0 = non-dominated)
        crowding_distance: Diversity measure
    """

    num_layers: int
    entanglement: EntanglementPattern
    gate_types: List[GateType]
    fitness_accuracy: float = 0.0
    fitness_complexity: float = 0.0
    rank: int = -1
    crowding_distance: float = 0.0

    def __post_init__(self):
        # Ensure gate_types matches num_layers
        while len(self.gate_types) < self.num_layers:
            self.gate_types.append(np.random.choice(list(GateType)))
        self.gate_types = self.gate_types[: self.num_layers]

    def copy(self):
        """Create a deep copy."""
        return CircuitChromosome(
            num_layers=self.num_layers,
            entanglement=self.entanglement,
            gate_types=self.gate_types.copy(),
            fitness_accuracy=self.fitness_accuracy,
            fitness_complexity=self.fitness_complexity,
            rank=self.rank,
            crowding_distance=self.crowding_distance,
        )

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "num_layers": self.num_layers,
            "entanglement": self.entanglement.value,
            "gate_types": [g.value for g in self.gate_types],
            "fitness_accuracy": self.fitness_accuracy,
            "fitness_complexity": self.fitness_complexity,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CircuitChromosome":
        """Create from dictionary."""
        return cls(
            num_layers=d["num_layers"],
            entanglement=EntanglementPattern(d["entanglement"]),
            gate_types=[GateType(g) for g in d["gate_types"]],
        )

    def __hash__(self):
        """Hash for caching."""
        return hash((self.num_layers, self.entanglement, tuple(self.gate_types)))

    def __eq__(self, other):
        if not isinstance(other, CircuitChromosome):
            return False
        return (
            self.num_layers == other.num_layers
            and self.entanglement == other.entanglement
            and self.gate_types == other.gate_types
        )


def compute_circuit_complexity(chromosome: CircuitChromosome, n_qubits: int) -> float:
    """
    Compute circuit complexity score.

    Complexity = num_layers * avg_gates_per_layer + entanglement_cost

    Lower is better.
    """
    # Gates per layer based on gate type
    gates_per_type = {
        GateType.RY: 1,
        GateType.RZ: 1,
        GateType.RX: 1,
        GateType.RY_RZ: 2,
        GateType.RX_RY: 2,
        GateType.RX_RZ: 2,
        GateType.RX_RY_RZ: 3,
    }

    avg_gates = np.mean([gates_per_type[g] for g in chromosome.gate_types])

    # Entanglement cost
    entanglement_cost = {
        EntanglementPattern.LINEAR: 0,
        EntanglementPattern.CIRCULAR: 5,
        EntanglementPattern.ALL_TO_ALL: 10,
    }

    # CNOTs per layer based on entanglement
    cnots_per_pattern = {
        EntanglementPattern.LINEAR: n_qubits - 1,
        EntanglementPattern.CIRCULAR: n_qubits,
        EntanglementPattern.ALL_TO_ALL: n_qubits * (n_qubits - 1) // 2,
    }

    complexity = (
        chromosome.num_layers
        * (avg_gates * n_qubits + cnots_per_pattern[chromosome.entanglement])
        + entanglement_cost[chromosome.entanglement]
    )

    return complexity


def create_random_chromosome(
    layer_bounds: Tuple[int, int] = (1, 6),
) -> CircuitChromosome:
    """Create a random circuit chromosome."""
    num_layers = np.random.randint(layer_bounds[0], layer_bounds[1] + 1)
    entanglement = np.random.choice(list(EntanglementPattern))
    gate_types = [np.random.choice(list(GateType)) for _ in range(num_layers)]

    return CircuitChromosome(
        num_layers=num_layers, entanglement=entanglement, gate_types=gate_types
    )


def dominates(a: CircuitChromosome, b: CircuitChromosome) -> bool:
    """
    Check if chromosome a dominates b.

    a dominates b if:
    - a is at least as good as b in all objectives
    - a is strictly better in at least one objective

    Objectives: maximize accuracy, minimize complexity
    """
    better_accuracy = a.fitness_accuracy >= b.fitness_accuracy
    better_complexity = a.fitness_complexity <= b.fitness_complexity

    strictly_better_acc = a.fitness_accuracy > b.fitness_accuracy
    strictly_better_comp = a.fitness_complexity < b.fitness_complexity

    return (
        better_accuracy
        and better_complexity
        and (strictly_better_acc or strictly_better_comp)
    )


def non_dominated_sort(population: List[CircuitChromosome]) -> List[List[int]]:
    """
    Sort population into Pareto fronts.

    Returns list of fronts, each containing indices of chromosomes.
    """
    n = len(population)
    domination_count = [0] * n  # How many dominate this individual
    dominated_set = [[] for _ in range(n)]  # Who this individual dominates
    fronts = [[]]

    # Calculate domination relationships
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(population[i], population[j]):
                dominated_set[i].append(j)
                domination_count[j] += 1
            elif dominates(population[j], population[i]):
                dominated_set[j].append(i)
                domination_count[i] += 1

    # Find first front (non-dominated)
    for i in range(n):
        if domination_count[i] == 0:
            population[i].rank = 0
            fronts[0].append(i)

    # Build subsequent fronts
    current_front = 0
    while fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominated_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    population[j].rank = current_front + 1
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)

    # Remove empty last front
    if not fronts[-1]:
        fronts.pop()

    return fronts


def compute_crowding_distance(population: List[CircuitChromosome], front: List[int]):
    """
    Compute crowding distance for chromosomes in a front.

    Crowding distance measures how isolated a solution is in objective space.
    Higher distance = more diverse = preferred in selection.
    """
    n = len(front)
    if n <= 2:
        for idx in front:
            population[idx].crowding_distance = float("inf")
        return

    # Initialize distances
    for idx in front:
        population[idx].crowding_distance = 0.0

    # For each objective
    for obj_func in ["fitness_accuracy", "fitness_complexity"]:
        # Sort by objective
        sorted_front = sorted(front, key=lambda i: getattr(population[i], obj_func))

        # Boundary solutions get infinite distance
        population[sorted_front[0]].crowding_distance = float("inf")
        population[sorted_front[-1]].crowding_distance = float("inf")

        # Calculate range
        obj_min = getattr(population[sorted_front[0]], obj_func)
        obj_max = getattr(population[sorted_front[-1]], obj_func)
        obj_range = obj_max - obj_min

        if obj_range == 0:
            continue

        # Calculate distance contribution
        for i in range(1, n - 1):
            prev_val = getattr(population[sorted_front[i - 1]], obj_func)
            next_val = getattr(population[sorted_front[i + 1]], obj_func)
            population[sorted_front[i]].crowding_distance += (
                next_val - prev_val
            ) / obj_range


def tournament_selection(
    population: List[CircuitChromosome], tournament_size: int = 3
) -> CircuitChromosome:
    """
    Select parent using tournament selection.

    Selects based on:
    1. Lower Pareto rank (better)
    2. If same rank, higher crowding distance (more diverse)
    """
    candidates = np.random.choice(len(population), tournament_size, replace=False)

    best_idx = candidates[0]
    for idx in candidates[1:]:
        if population[idx].rank < population[best_idx].rank:
            best_idx = idx
        elif (
            population[idx].rank == population[best_idx].rank
            and population[idx].crowding_distance
            > population[best_idx].crowding_distance
        ):
            best_idx = idx

    return population[best_idx].copy()


def crossover(
    parent1: CircuitChromosome, parent2: CircuitChromosome, crossover_rate: float = 0.8
) -> Tuple[CircuitChromosome, CircuitChromosome]:
    """
    Single-point crossover between two parents.
    """
    if np.random.random() > crossover_rate:
        return parent1.copy(), parent2.copy()

    # Crossover num_layers
    if np.random.random() < 0.5:
        child1_layers = parent1.num_layers
        child2_layers = parent2.num_layers
    else:
        child1_layers = parent2.num_layers
        child2_layers = parent1.num_layers

    # Crossover entanglement
    if np.random.random() < 0.5:
        child1_ent = parent1.entanglement
        child2_ent = parent2.entanglement
    else:
        child1_ent = parent2.entanglement
        child2_ent = parent1.entanglement

    # Crossover gate types (single point)
    max_layers = max(len(parent1.gate_types), len(parent2.gate_types))

    # Pad gate types to same length
    gates1 = parent1.gate_types + [
        np.random.choice(list(GateType))
        for _ in range(max_layers - len(parent1.gate_types))
    ]
    gates2 = parent2.gate_types + [
        np.random.choice(list(GateType))
        for _ in range(max_layers - len(parent2.gate_types))
    ]

    crossover_point = np.random.randint(1, max_layers) if max_layers > 1 else 1

    child1_gates = gates1[:crossover_point] + gates2[crossover_point:]
    child2_gates = gates2[:crossover_point] + gates1[crossover_point:]

    child1 = CircuitChromosome(
        num_layers=child1_layers,
        entanglement=child1_ent,
        gate_types=child1_gates[:child1_layers],
    )

    child2 = CircuitChromosome(
        num_layers=child2_layers,
        entanglement=child2_ent,
        gate_types=child2_gates[:child2_layers],
    )

    return child1, child2


def mutate(
    chromosome: CircuitChromosome,
    mutation_rate: float = 0.2,
    layer_bounds: Tuple[int, int] = (1, 6),
) -> CircuitChromosome:
    """
    Mutate chromosome with given probability.
    """
    if np.random.random() > mutation_rate:
        return chromosome

    mutated = chromosome.copy()

    # Choose mutation type
    mutation_type = np.random.choice(["layers", "entanglement", "gates"])

    if mutation_type == "layers":
        # Change number of layers by +/- 1
        delta = np.random.choice([-1, 1])
        mutated.num_layers = np.clip(
            mutated.num_layers + delta, layer_bounds[0], layer_bounds[1]
        )
        # Adjust gate_types
        while len(mutated.gate_types) < mutated.num_layers:
            mutated.gate_types.append(np.random.choice(list(GateType)))
        mutated.gate_types = mutated.gate_types[: mutated.num_layers]

    elif mutation_type == "entanglement":
        # Change entanglement pattern
        other_patterns = [p for p in EntanglementPattern if p != mutated.entanglement]
        mutated.entanglement = np.random.choice(other_patterns)

    else:  # gates
        # Change a random gate type
        if mutated.gate_types:
            idx = np.random.randint(len(mutated.gate_types))
            other_gates = [g for g in GateType if g != mutated.gate_types[idx]]
            mutated.gate_types[idx] = np.random.choice(other_gates)

    return mutated


class NSGAII:
    """
    NSGA-II algorithm for quantum circuit architecture search.
    """

    def __init__(
        self,
        population_size: int = 20,
        n_generations: int = 15,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.2,
        tournament_size: int = 3,
        layer_bounds: Tuple[int, int] = (1, 4),
        early_stop_threshold: float = 0.70,
        fitness_evaluator=None,
        n_qubits: int = 10,
        verbose: bool = True,
    ):
        """
        Initialize NSGA-II.

        Args:
            population_size: Number of chromosomes
            n_generations: Number of generations
            crossover_rate: Probability of crossover
            mutation_rate: Probability of mutation
            tournament_size: Tournament selection size
            layer_bounds: (min_layers, max_layers)
            early_stop_threshold: Skip chromosomes with accuracy below this
            fitness_evaluator: Function(chromosome, X, y) -> accuracy
            n_qubits: Number of qubits (for complexity calculation)
            verbose: Print progress
        """
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.layer_bounds = layer_bounds
        self.early_stop_threshold = early_stop_threshold
        self.fitness_evaluator = fitness_evaluator
        self.n_qubits = n_qubits
        self.verbose = verbose

        # Results
        self.population_ = None
        self.pareto_front_ = None
        self.history_ = []
        self.fitness_cache_ = {}

    def _evaluate_chromosome(self, chromosome: CircuitChromosome, X, y):
        """Evaluate chromosome fitness."""
        # Check cache
        key = hash(chromosome)
        if key in self.fitness_cache_:
            cached = self.fitness_cache_[key]
            chromosome.fitness_accuracy = cached[0]
            chromosome.fitness_complexity = cached[1]
            return

        # Compute complexity (always)
        complexity = compute_circuit_complexity(chromosome, self.n_qubits)
        chromosome.fitness_complexity = complexity

        # Compute accuracy using evaluator
        if self.fitness_evaluator is not None:
            try:
                accuracy = self.fitness_evaluator(chromosome, X, y)
            except Exception as e:
                if self.verbose:
                    print(f"    Evaluation failed: {e}")
                accuracy = 0.0
        else:
            accuracy = 0.5  # Default if no evaluator

        chromosome.fitness_accuracy = accuracy

        # Cache result
        self.fitness_cache_[key] = (accuracy, complexity)

    def _initialize_population(self) -> List[CircuitChromosome]:
        """Initialize diverse population."""
        population = []

        # Create diverse initial population
        for _ in range(self.population_size):
            chromosome = create_random_chromosome(self.layer_bounds)
            population.append(chromosome)

        return population

    def _select_next_generation(
        self, combined: List[CircuitChromosome]
    ) -> List[CircuitChromosome]:
        """Select next generation from combined parent+offspring population."""
        # Non-dominated sorting
        fronts = non_dominated_sort(combined)

        # Compute crowding distance for each front
        for front in fronts:
            compute_crowding_distance(combined, front)

        # Select individuals for next generation
        next_gen = []
        front_idx = 0

        while len(next_gen) + len(fronts[front_idx]) <= self.population_size:
            for idx in fronts[front_idx]:
                next_gen.append(combined[idx].copy())
            front_idx += 1
            if front_idx >= len(fronts):
                break

        # Fill remaining slots from last front by crowding distance
        if len(next_gen) < self.population_size and front_idx < len(fronts):
            remaining = self.population_size - len(next_gen)
            last_front = fronts[front_idx]

            # Sort by crowding distance (descending)
            sorted_front = sorted(
                last_front, key=lambda i: combined[i].crowding_distance, reverse=True
            )

            for idx in sorted_front[:remaining]:
                next_gen.append(combined[idx].copy())

        return next_gen

    def run(self, X, y):
        """
        Run NSGA-II optimization.

        Args:
            X: Feature matrix for fitness evaluation
            y: Labels

        Returns:
            Best chromosome(s) from Pareto front
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print("  NSGA-II Quantum Circuit Architecture Search")
            print("=" * 60)

        # Initialize population
        self.population_ = self._initialize_population()
        self.history_ = []

        # Main evolution loop
        for gen in range(self.n_generations):
            start_time = time.time()

            if self.verbose:
                print(f"\n--- Generation {gen + 1}/{self.n_generations} ---")

            # Evaluate population
            for i, chromosome in enumerate(self.population_):
                if self.verbose:
                    print(f"  Evaluating {i + 1}/{len(self.population_)}...", end="\r")
                self._evaluate_chromosome(chromosome, X, y)

            # Non-dominated sorting and crowding distance
            fronts = non_dominated_sort(self.population_)
            for front in fronts:
                compute_crowding_distance(self.population_, front)

            # Record history
            pareto_front = [self.population_[i] for i in fronts[0]]
            best_accuracy = max(c.fitness_accuracy for c in pareto_front)
            best_complexity = min(c.fitness_complexity for c in pareto_front)

            self.history_.append(
                {
                    "generation": gen + 1,
                    "pareto_size": len(pareto_front),
                    "best_accuracy": best_accuracy,
                    "best_complexity": best_complexity,
                    "pareto_front": [c.to_dict() for c in pareto_front],
                }
            )

            elapsed = time.time() - start_time

            if self.verbose:
                print(
                    f"  Pareto front size: {len(pareto_front)}, "
                    f"Best acc: {best_accuracy:.4f}, "
                    f"Best complexity: {best_complexity:.1f}, "
                    f"Time: {elapsed:.1f}s"
                )

            # Generate offspring (except last generation)
            if gen < self.n_generations - 1:
                offspring = []
                while len(offspring) < self.population_size:
                    # Selection
                    parent1 = tournament_selection(
                        self.population_, self.tournament_size
                    )
                    parent2 = tournament_selection(
                        self.population_, self.tournament_size
                    )

                    # Crossover
                    child1, child2 = crossover(parent1, parent2, self.crossover_rate)

                    # Mutation
                    child1 = mutate(child1, self.mutation_rate, self.layer_bounds)
                    child2 = mutate(child2, self.mutation_rate, self.layer_bounds)

                    offspring.extend([child1, child2])

                offspring = offspring[: self.population_size]

                # Combine and select next generation
                combined = self.population_ + offspring
                self.population_ = self._select_next_generation(combined)

        # Final Pareto front
        fronts = non_dominated_sort(self.population_)
        self.pareto_front_ = [self.population_[i] for i in fronts[0]]

        if self.verbose:
            print("\n" + "=" * 60)
            print("  NSGA-II Complete")
            print("=" * 60)
            print(f"\nFinal Pareto front ({len(self.pareto_front_)} solutions):")
            for i, c in enumerate(
                sorted(
                    self.pareto_front_, key=lambda x: x.fitness_accuracy, reverse=True
                )
            ):
                print(
                    f"  {i + 1}. Acc={c.fitness_accuracy:.4f}, "
                    f"Complexity={c.fitness_complexity:.1f}, "
                    f"Layers={c.num_layers}, "
                    f"Entanglement={c.entanglement.value}"
                )

        return self.pareto_front_

    def get_best_balanced(self) -> CircuitChromosome:
        """Get solution with best balance of accuracy and complexity."""
        if not self.pareto_front_:
            return None

        # Normalize objectives
        accuracies = np.array([c.fitness_accuracy for c in self.pareto_front_])
        complexities = np.array([c.fitness_complexity for c in self.pareto_front_])

        acc_norm = (accuracies - accuracies.min()) / (
            accuracies.max() - accuracies.min() + 1e-8
        )
        comp_norm = (complexities - complexities.min()) / (
            complexities.max() - complexities.min() + 1e-8
        )

        # Score = accuracy - complexity (both normalized)
        scores = acc_norm - comp_norm

        best_idx = np.argmax(scores)
        return self.pareto_front_[best_idx]

    def get_best_accuracy(self) -> CircuitChromosome:
        """Get solution with highest accuracy."""
        if not self.pareto_front_:
            return None
        return max(self.pareto_front_, key=lambda c: c.fitness_accuracy)

    def get_lowest_complexity(self) -> CircuitChromosome:
        """Get solution with lowest complexity."""
        if not self.pareto_front_:
            return None
        return min(self.pareto_front_, key=lambda c: c.fitness_complexity)

    def plot_pareto_front(self, save_path: str = None):
        """Plot Pareto front evolution."""
        if not self.history_:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Pareto front
        if self.pareto_front_:
            accuracies = [c.fitness_accuracy for c in self.pareto_front_]
            complexities = [c.fitness_complexity for c in self.pareto_front_]

            axes[0].scatter(complexities, accuracies, c="blue", s=100, alpha=0.7)
            axes[0].set_xlabel("Circuit Complexity")
            axes[0].set_ylabel("Validation Accuracy")
            axes[0].set_title("Final Pareto Front")
            axes[0].grid(True, alpha=0.3)

            # Annotate points
            for i, c in enumerate(self.pareto_front_):
                axes[0].annotate(
                    f"L{c.num_layers}",
                    (c.fitness_complexity, c.fitness_accuracy),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                )

        # Plot 2: Evolution over generations
        generations = [h["generation"] for h in self.history_]
        best_acc = [h["best_accuracy"] for h in self.history_]

        axes[1].plot(generations, best_acc, "b-o", linewidth=2)
        axes[1].set_xlabel("Generation")
        axes[1].set_ylabel("Best Accuracy")
        axes[1].set_title("Best Accuracy Over Generations")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Pareto front plot saved to {save_path}")

        plt.show()


def create_fitness_evaluator(
    qsvm_class,
    kernel_class,
    n_samples: int = 1000,
    cv_folds: int = 3,
    max_iterations: int = 10,
    verbose: bool = False,
):
    """
    Create a fitness evaluator function for NSGA-II.

    Args:
        qsvm_class: LS-QSVM class
        kernel_class: Quantum kernel class
        n_samples: Max samples for evaluation
        cv_folds: Cross-validation folds
        max_iterations: Max training iterations per fold
        verbose: Print progress

    Returns:
        Evaluator function
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score

    def evaluator(chromosome: CircuitChromosome, X, y):
        # Subsample if needed
        if len(X) > n_samples:
            indices = np.random.choice(len(X), n_samples, replace=False)
            X_sub = X[indices]
            y_sub = y[indices]
        else:
            X_sub = X
            y_sub = y

        # Cross-validation
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        accuracies = []

        for train_idx, val_idx in skf.split(X_sub, y_sub):
            X_tr, X_val = X_sub[train_idx], X_sub[val_idx]
            y_tr, y_val = y_sub[train_idx], y_sub[val_idx]

            try:
                # Build quantum kernel with chromosome architecture
                n_qubits = X_tr.shape[1]
                qkc = kernel_class(
                    n_qubits=n_qubits,
                    n_layers=chromosome.num_layers,
                    entanglement=chromosome.entanglement.value,
                    gate_types=[g.value for g in chromosome.gate_types],
                )

                # Compute kernel
                K_train = qkc.build_kernel_matrix(X_tr)

                # Train QSVM
                model = qsvm_class(gamma=1.0, prune_eps=1e-3)
                model.fit(K_train, y_tr, verbose=False)

                # Evaluate
                K_val = qkc.build_test_kernel_matrix(X_tr[model.support_mask], X_val)
                y_pred = model.predict(K_val)

                acc = accuracy_score(y_val, y_pred)
                accuracies.append(acc)

            except Exception as e:
                if verbose:
                    print(f"    CV fold failed: {e}")
                accuracies.append(0.0)

        return np.mean(accuracies) if accuracies else 0.0

    return evaluator


if __name__ == "__main__":
    # Test NSGA-II with mock fitness function
    print("Testing NSGA-II implementation...")

    def mock_evaluator(chromosome, X, y):
        """Mock fitness based on architecture properties."""
        # Simulate accuracy based on architecture
        base_acc = 0.7
        layer_bonus = 0.03 * chromosome.num_layers

        ent_bonus = {
            EntanglementPattern.LINEAR: 0.05,
            EntanglementPattern.CIRCULAR: 0.08,
            EntanglementPattern.ALL_TO_ALL: 0.10,
        }[chromosome.entanglement]

        noise = np.random.normal(0, 0.02)

        return min(0.99, max(0.5, base_acc + layer_bonus + ent_bonus + noise))

    # Create mock data
    X_mock = np.random.randn(500, 10)
    y_mock = np.random.choice([-1, 1], 500)

    # Run NSGA-II
    nsga = NSGAII(
        population_size=10,
        n_generations=5,
        layer_bounds=(1, 4),
        fitness_evaluator=mock_evaluator,
        n_qubits=10,
        verbose=True,
    )

    pareto_front = nsga.run(X_mock, y_mock)

    print("\n\nBest balanced solution:")
    best = nsga.get_best_balanced()
    if best:
        print(f"  Layers: {best.num_layers}")
        print(f"  Entanglement: {best.entanglement.value}")
        print(f"  Gates: {[g.value for g in best.gate_types]}")
        print(f"  Accuracy: {best.fitness_accuracy:.4f}")
        print(f"  Complexity: {best.fitness_complexity:.1f}")

    # Plot
    nsga.plot_pareto_front("nsga_pareto_test.png")
