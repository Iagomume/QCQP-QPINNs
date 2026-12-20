"""Plots for a single TrainingResult or a dictionary of named runs."""

import numpy as np


# Iago's solution and loss sweeps + Fabian's training markers and loss styles
def _runs(results):
    if isinstance(results, dict):
        if not results:
            raise ValueError("No runs to plot")
        return results
    return {results.config.circuit.feature_map: results}


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    return ax


def _finish(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    return ax


def plot_solution(results, ax=None, *, extrapolate=False, show_points=True):
    """Compare runs for the same reference solution and training interval."""
    ax = _axes(ax)
    runs = _runs(results)
    first = next(iter(runs.values()))
    domain = first.config.domain
    end = domain.x_test_max if extrapolate else domain.x_max
    x = np.linspace(domain.x_min, end, domain.num_eval)
    reference = first.problem.analytical_sol
    if reference is not None:
        y_exact = reference(x)
        ax.plot(x, y_exact, color="black", linewidth=2.3, label="Reference")

    for label, result in runs.items():
        grid = result.config.domain
        if (grid.x_min, grid.x_max, grid.x_test_max) != (domain.x_min, domain.x_max, domain.x_test_max):
            raise ValueError("Use a common domain for a solution comparison.")
        other = result.problem.analytical_sol
        if (reference is None) != (other is None) or (
            reference is not None and not np.allclose(y_exact, other(x))
        ):
            raise ValueError("Use a separate plot for each reference solution.")
        line, = ax.plot(x, result.predict(x), "--", linewidth=1.8, label=str(label))
        if show_points:
            x_train = result.problem.x_values
            ax.scatter(x_train, result.predict(x_train), color=line.get_color(), s=13, zorder=3)

    if extrapolate:
        ax.axvline(domain.x_max, color="0.35", linewidth=1, linestyle=":")
        ax.axvspan(domain.x_max, end, color="0.5", alpha=0.13, label="Extrapolation")
    ax.set_xlim(domain.x_min, end)
    return _finish(ax, "$x$", r"$f_\theta(x)$")


def plot_extrapolation(results, ax=None):
    """Shade the unseen interval to the right of the training endpoint."""
    return plot_solution(results, ax, extrapolate=True, show_points=False)


def plot_loss(results, ax=None):
    """Dashed physics losses and solid quality losses share an update index."""
    ax = _axes(ax)
    for label, result in _runs(results).items():
        steps = np.arange(len(result.loss_history))
        line, = ax.semilogy(steps, result.loss_history, "--", label=rf"$L_F$ {label}")
        if result.problem.analytical_sol is not None:
            ax.semilogy(steps, result.lq_history, color=line.get_color(), label=rf"$L_Q$ {label}")
    return _finish(ax, "Adam updates", "Mean squared error")
