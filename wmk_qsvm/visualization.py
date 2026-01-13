"""
Visualization and Analysis Module for WMK-QSVM

Provides functions for:
- Plotting kernel weights
- Confusion matrix visualization
- ROC curves
- Performance comparison charts
- Kernel matrix heatmaps
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


def plot_kernel_weights(
    kernel_weights: Dict[str, float],
    title: str = "Learned Kernel Weights",
    save_path: str = None,
    figsize: Tuple[int, int] = (8, 5),
):
    """
    Plot bar chart of kernel weights.

    Parameters
    ----------
    kernel_weights : dict
        Dictionary mapping kernel names to weights
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    figsize : tuple
        Figure size
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    fig, ax = plt.subplots(figsize=figsize)

    kernels = list(kernel_weights.keys())
    weights = list(kernel_weights.values())
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(kernels)))

    bars = ax.bar(kernels, weights, color=colors, edgecolor="black")

    # Add value labels on bars
    for bar, weight in zip(bars, weights):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{weight:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Quantum Kernel Type", fontsize=12)
    ax.set_ylabel("Weight", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(weights) * 1.15)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str] = None,
    title: str = "Confusion Matrix",
    save_path: str = None,
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = "Blues",
):
    """
    Plot confusion matrix heatmap.

    Parameters
    ----------
    confusion_matrix : ndarray
        Confusion matrix (n_classes x n_classes)
    class_names : list, optional
        Names for each class
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    cmap : str
        Colormap name
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    cm = np.array(confusion_matrix)

    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(cm))]

    fig, ax = plt.subplots(figsize=figsize)

    if HAS_SEABORN:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar=True,
        )
    else:
        im = ax.imshow(cm, cmap=cmap)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)

        # Add text annotations
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )

        plt.colorbar(im, ax=ax)

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def plot_performance_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = None,
    title: str = "Model Performance Comparison",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 6),
):
    """
    Plot bar chart comparing multiple models across metrics.

    Parameters
    ----------
    results : dict
        Dictionary of {model_name: {metric: value}}
    metrics : list, optional
        Metrics to plot (default: accuracy, f1_macro)
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    if metrics is None:
        metrics = ["accuracy", "f1_macro"]

    models = list(results.keys())
    n_models = len(models)
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n_models)
    width = 0.8 / n_metrics

    colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))

    for i, metric in enumerate(metrics):
        values = [results[m].get(metric, 0) for m in models]
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=metric, color=colors[i])

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def plot_kernel_matrix(
    K: np.ndarray,
    title: str = "Kernel Matrix",
    save_path: str = None,
    figsize: Tuple[int, int] = (8, 7),
    cmap: str = "viridis",
):
    """
    Plot kernel matrix heatmap.

    Parameters
    ----------
    K : ndarray
        Kernel matrix (N x N)
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    cmap : str
        Colormap name
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(K, cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, label="Kernel Value")

    ax.set_xlabel("Sample Index", fontsize=12)
    ax.set_ylabel("Sample Index", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def plot_training_history(
    history: List[Dict],
    metric: str = "best_score",
    title: str = "Weight Optimization History",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 5),
):
    """
    Plot optimization history for kernel weights.

    Parameters
    ----------
    history : list
        List of {generation: ..., best_score: ...} dictionaries
    metric : str
        Metric to plot
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    fig, ax = plt.subplots(figsize=figsize)

    generations = [h.get("generation", i) for i, h in enumerate(history)]
    scores = [h.get(metric, 0) for h in history]

    ax.plot(generations, scores, "b-", linewidth=2, marker="o", markersize=4)

    # Highlight best
    best_idx = np.argmax(scores)
    ax.scatter(
        [generations[best_idx]],
        [scores[best_idx]],
        color="red",
        s=100,
        zorder=5,
        label=f"Best: {scores[best_idx]:.4f}",
    )

    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def plot_ablation_study(
    ablation_results: Dict[str, Dict[str, float]],
    metric: str = "f1_macro",
    title: str = "Ablation Study Results",
    save_path: str = None,
    figsize: Tuple[int, int] = (12, 6),
):
    """
    Plot ablation study results showing impact of each kernel.

    Parameters
    ----------
    ablation_results : dict
        Dictionary of {config_name: {metric: value}}
    metric : str
        Metric to plot
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualization")
        return

    # Filter valid results
    valid_results = {
        k: v for k, v in ablation_results.items() if metric in v and "error" not in v
    }

    if not valid_results:
        print("No valid ablation results to plot")
        return

    # Sort by number of kernels, then by score
    configs = sorted(
        valid_results.keys(), key=lambda x: (x.count("+"), -valid_results[x][metric])
    )
    scores = [valid_results[c][metric] for c in configs]

    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(configs)))
    bars = ax.barh(range(len(configs)), scores, color=colors)

    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(score + 0.01, i, f"{score:.4f}", va="center", fontsize=9)

    ax.set_yticks(range(len(configs)))
    ax.set_yticklabels(configs, fontsize=10)
    ax.set_xlabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, max(scores) * 1.15)

    # Add vertical line for best single kernel
    single_kernel_scores = [valid_results[c][metric] for c in configs if "+" not in c]
    if single_kernel_scores:
        ax.axvline(
            x=max(single_kernel_scores),
            color="red",
            linestyle="--",
            label="Best single kernel",
            alpha=0.7,
        )
        ax.legend(loc="lower right")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig, ax


def create_results_report(
    results,  # ExperimentResults or dict
    output_dir: str = "results/reports",
    format: str = "html",
) -> str:
    """
    Create a comprehensive results report.

    Parameters
    ----------
    results : ExperimentResults or dict
        Experiment results
    output_dir : str
        Output directory
    format : str
        Output format ('html' or 'markdown')

    Returns
    -------
    report_path : str
        Path to generated report
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(results, "to_dict"):
        results_dict = results.to_dict()
    else:
        results_dict = results

    # Generate report content
    if format == "markdown":
        content = _generate_markdown_report(results_dict)
        ext = ".md"
    else:
        content = _generate_html_report(results_dict)
        ext = ".html"

    report_path = (
        output_dir / f"report_{results_dict.get('experiment_id', 'unknown')}{ext}"
    )

    with open(report_path, "w") as f:
        f.write(content)

    print(f"Report saved to {report_path}")
    return str(report_path)


def _generate_markdown_report(results: Dict) -> str:
    """Generate markdown report content."""
    lines = [
        f"# WMK-QSVM Experiment Report",
        f"",
        f"**Experiment ID:** {results.get('experiment_id', 'N/A')}",
        f"**Dataset:** {results.get('dataset', 'N/A')}",
        f"**Timestamp:** {results.get('timestamp', 'N/A')}",
        f"",
        f"## Model Configuration",
        f"",
        f"- **Number of Qubits:** {results.get('n_qubits', 'N/A')}",
        f"- **Kernel Types:** {results.get('kernel_types', [])}",
        f"- **Training Time:** {results.get('training_time_seconds', 0):.2f} seconds",
        f"",
        f"## Learned Kernel Weights",
        f"",
    ]

    kernel_weights = results.get("kernel_weights", {})
    for kernel, weight in kernel_weights.items():
        lines.append(f"- **{kernel}:** {weight:.4f}")

    lines.extend(
        [
            f"",
            f"## Test Results",
            f"",
        ]
    )

    test_metrics = results.get("test_metrics", {})
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            lines.append(f"- **{metric}:** {value:.4f}")

    lines.extend(
        [
            f"",
            f"## Baseline Comparisons",
            f"",
        ]
    )

    baseline_results = results.get("baseline_results", {})
    for model, metrics in baseline_results.items():
        acc = metrics.get("accuracy", 0)
        f1 = metrics.get("f1_macro", 0)
        lines.append(f"- **{model}:** Accuracy={acc:.4f}, F1={f1:.4f}")

    return "\n".join(lines)


def _generate_html_report(results: Dict) -> str:
    """Generate HTML report content."""
    kernel_weights = results.get("kernel_weights", {})
    test_metrics = results.get("test_metrics", {})
    baseline_results = results.get("baseline_results", {})

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>WMK-QSVM Experiment Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .highlight {{ background-color: #e8f4f8; font-weight: bold; }}
    </style>
</head>
<body>
    <h1>WMK-QSVM Experiment Report</h1>
    
    <p><strong>Experiment ID:</strong> {results.get("experiment_id", "N/A")}</p>
    <p><strong>Dataset:</strong> {results.get("dataset", "N/A")}</p>
    <p><strong>Timestamp:</strong> {results.get("timestamp", "N/A")}</p>
    
    <h2>Model Configuration</h2>
    <table>
        <tr><th>Parameter</th><th>Value</th></tr>
        <tr><td>Number of Qubits</td><td>{results.get("n_qubits", "N/A")}</td></tr>
        <tr><td>Kernel Types</td><td>{", ".join(results.get("kernel_types", []))}</td></tr>
        <tr><td>Training Time</td><td>{results.get("training_time_seconds", 0):.2f} seconds</td></tr>
    </table>
    
    <h2>Learned Kernel Weights</h2>
    <table>
        <tr><th>Kernel</th><th>Weight</th></tr>
        {"".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" for k, v in kernel_weights.items())}
    </table>
    
    <h2>Test Results</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
        {"".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" for k, v in test_metrics.items() if isinstance(v, (int, float)))}
    </table>
    
    <h2>Baseline Comparisons</h2>
    <table>
        <tr><th>Model</th><th>Accuracy</th><th>F1 (macro)</th></tr>
        {"".join(f"<tr><td>{m}</td><td>{metrics.get("accuracy", 0):.4f}</td><td>{metrics.get("f1_macro", 0):.4f}</td></tr>" for m, metrics in baseline_results.items())}
    </table>
</body>
</html>
"""
    return html
