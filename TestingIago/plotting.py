from dataclasses import replace
from pathlib import Path
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import quantum_circuit as qcirc

def evaluate_solution(x_grid, problem, circuit_cfg, final_params):
    "Vectorized evaluation of solution for a certain ODE with using the final parameters"
    "after the training and a certain grid for the x-axis"

    num_qubits = circuit_cfg.num_qubits
    d_layers = circuit_cfg.d_layers
    ansatz = circuit_cfg.ansatz
    depth_b = circuit_cfg.depth_b
    N_b = circuit_cfg.N_b

    phi_fm = qcirc.get_feature_map(circuit_cfg.feature_map) # Get phi from corresponding feature map

    def eval_circuit(phi_i, params):
        "Single evaluation of the circuit"
        return qcirc.evaluate_circuit(phi_i, num_qubits, params, d_layers, ansatz, depth_b, N_b)

    batch_eval = jax.jit(jax.vmap(eval_circuit, in_axes=(0, None)))

    phi_grid = jax.vmap(phi_fm, in_axes=(None, 0))(num_qubits, x_grid)
    f_raw = batch_eval(phi_grid, final_params)

    phi_0 = phi_fm(num_qubits, problem.x_values[0])
    f_0 = eval_circuit(phi_0, final_params)

    return (problem.u_0 - f_0) + f_raw

def _plot_sweep(
    problem,
    circuit_cfg,
    final_params_dict,
    loss_history_dict,
    lq_history_dict,
    sweep_values,
    cfg_field,
    color_map,
    label_fn,
    file_tag,
    num_points=500,
    save_dir=None,
    show=False,
):
    """Shared helper to plot and save merged solution and loss curves for any config sweep."""
    x_min = float(jnp.min(problem.x_values))
    x_max = float(jnp.max(problem.x_values))
    x_dense = jnp.linspace(x_min, x_max, num_points)
    x_dense_np = np.asarray(x_dense)

    fig_sol, ax_sol = plt.subplots(figsize=(8, 5))
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))

    if problem.analytical_sol is not None:
        u_exact = np.asarray(problem.analytical_sol(x_dense))
        ax_sol.plot(x_dense_np, u_exact, color="tab:orange", linewidth=3.5, label="$u(x)$")

    for idx, val in enumerate(sweep_values):
        color = color_map.get(val, f"C{idx}")
        label = label_fn(val)
        run_cfg = replace(circuit_cfg, **{cfg_field: val})

        final_params = final_params_dict[val]
        loss_history = loss_history_dict[val]
        lq_history = lq_history_dict[val]

        # -------- Figure 1: Solution f(x) --------
        f_dense = np.asarray(evaluate_solution(x_dense, problem, run_cfg, final_params))
        ax_sol.plot(x_dense_np, f_dense, color=color, linewidth=2, linestyle="--", label=label)

        # -------- Figure 2: Loss curves --------
        steps = np.arange(1, len(loss_history) + 1)
        ax_loss.semilogy(steps, loss_history, color=color, linewidth=2, linestyle="--", label=f"$L_F$ {label}")
        if problem.analytical_sol is not None:
            ax_loss.semilogy(steps, lq_history, color=color, linewidth=2, linestyle="-", label=f"$L_Q$ {label}")

    ax_sol.set_xlabel("$x$")
    ax_sol.set_ylabel("$f(x)$")
    ax_sol.grid(True, alpha=0.3)
    ax_sol.legend()
    fig_sol.tight_layout()

    ax_loss.set_xlabel("$n_j$")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, which="both", alpha=0.3)
    ax_loss.legend()
    fig_loss.tight_layout()

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig_sol.savefig(out_dir / f"{problem.name}_{file_tag}_solution.pdf", bbox_inches="tight", pad_inches=0.15)
        fig_loss.savefig(out_dir / f"{problem.name}_{file_tag}_loss.pdf", bbox_inches="tight", pad_inches=0.15)

    if show:
        plt.show()
    else:
        plt.close(fig_sol)
        plt.close(fig_loss)


def plot_results_fm(
    problem, circuit_cfg, final_params_fm, loss_history_fm, lq_history_fm,
    feature_maps, num_points=500, save_dir=None, show=False,
):
    """Plots merged solution f(x) and loss curves across multiple feature maps."""
    _plot_sweep(
        problem=problem,
        circuit_cfg=circuit_cfg,
        final_params_dict=final_params_fm,
        loss_history_dict=loss_history_fm,
        lq_history_dict=lq_history_fm,
        sweep_values=feature_maps,
        cfg_field="feature_map",
        color_map={"Prod": "tab:red", "Cheb": "tab:green", "ChebT": "tab:blue"},
        label_fn=lambda fm: fm,
        file_tag="fm",
        num_points=num_points,
        save_dir=save_dir,
        show=show,
    )


def plot_results_d(
    problem, circuit_cfg, final_params_d, loss_history_d, lq_history_d,
    depths, num_points=500, save_dir=None, show=False,
):
    """Plots merged solution f(x) and loss curves across multiple ansatz depths."""
    _plot_sweep(
        problem=problem,
        circuit_cfg=circuit_cfg,
        final_params_dict=final_params_d,
        loss_history_dict=loss_history_d,
        lq_history_dict=lq_history_d,
        sweep_values=depths,
        cfg_field="d_layers",
        color_map={3: "tab:red", 6: "tab:green", 12: "tab:blue", 24: "tab:purple"},
        label_fn=lambda d: f"$d={d}$",
        file_tag="depth",
        num_points=num_points,
        save_dir=save_dir,
        show=show,
    )