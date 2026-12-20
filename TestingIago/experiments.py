import jax.numpy as jnp
from dataclasses import dataclass

import solver
import odes
import plotting

@dataclass(frozen=True)
class CircuitConfig:
    num_qubits: int = 6
    d_layers: int = 5
    ansatz: str = "hea" # looked up in qcirc.build_circuit
    depth_b: int = 1
    N_b: int = 3
    feature_map: str = "ChebT" # looked up in qcirc.FEATURE_MAPS


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 250
    learning_rate: float = 0.025
    use_psr: bool = False
    seed: int = 42

def ODE_example_feature_maps(lamb, k, u_0, output_dir, n_grid=20, steps=250, d_layers=5):
    "In this experiment we evaluate the example ODE with 3 different feature"
    "maps, ploting both the predicted soluiton and the loss over the"
    "training for each feature map"

    feature_maps = ["Prod", "Cheb", "ChebT"]

    problem = odes.make_inhomogeneous_ode(lamb=lamb, k=k, u_0=u_0, x_values=jnp.linspace(0.0, 0.9, n_grid))
    train_cfg = TrainConfig(steps=steps, learning_rate=0.01, use_psr=False, seed=42)

    final_params_fm, loss_history_fm, lq_history_fm = {}, {}, {}

    for fm in feature_maps:
        print(f"[lam={lamb}] Evaluating feature map: {fm}")
    
        circuit_cfg = CircuitConfig(num_qubits=6, d_layers=d_layers, ansatz="hea", depth_b=1, N_b=3, feature_map=fm)
        
        final_params, loss_history, lq_history = solver.run_experiment(problem, circuit_cfg, train_cfg)

        final_params_fm[fm] = final_params
        loss_history_fm[fm] = loss_history
        lq_history_fm[fm] = lq_history
        print()

    plotting.plot_results_fm(problem, circuit_cfg, final_params_fm, loss_history_fm, lq_history_fm,
                             feature_maps, num_points=500, save_dir=output_dir, show=False)


def ODE_example_ansatz_depths(lamb, k, u_0, output_dir, n_grid=20, steps=250):
    "In this experiment we evaluate the example ODE with 4 different ansatz"
    "depths, ploting both the predicted soluiton and the loss over the"
    "training for each depth"

    depths = [3, 6, 12, 24]

    problem = odes.make_inhomogeneous_ode(lamb=lamb, k=k, u_0=u_0, x_values=jnp.linspace(0.0, 0.9, n_grid))
    train_cfg = TrainConfig(steps=steps, learning_rate=0.01, use_psr=False, seed=42)

    final_params_d, loss_history_d, lq_history_d = {}, {}, {}

    for d in depths:
        print(f"[lam={lamb}] Evaluating depth: d={d}")
    
        circuit_cfg = CircuitConfig(num_qubits=6, d_layers=d, ansatz="hea", depth_b=1, N_b=3, feature_map="ChebT")
        
        final_params, loss_history, lq_history = solver.run_experiment(problem, circuit_cfg, train_cfg)
        final_params_d[d] = final_params
        loss_history_d[d] = loss_history
        lq_history_d[d] = lq_history
        print()

    plotting.plot_results_d(problem, circuit_cfg, final_params_d, loss_history_d, lq_history_d,
                            depths, num_points=500, save_dir=output_dir, show=False)  


def ODE_non_trivial_feature_maps(u_0, output_dir, n_grid=100, steps=200, d_layers=5):
    "In this experiment we evaluate the non trivial dynamics ODE with 2 different feature"
    "maps, ploting both the predicted soluiton and the loss over the"
    "training for each feature map"

    feature_maps = ["Cheb", "ChebT"]

    problem = odes.make_non_trivial_dyn_ode(u_0=u_0, x_values=jnp.linspace(0.0, 0.9, n_grid))
    train_cfg = TrainConfig(steps=steps, learning_rate=0.01, use_psr=False, seed=42)

    final_params_fm, loss_history_fm, lq_history_fm = {}, {}, {}

    for fm in feature_maps:
        print(f"Evaluating feature map: {fm}")
    
        circuit_cfg = CircuitConfig(num_qubits=6, d_layers=d_layers, ansatz="hea", depth_b=1, N_b=3, feature_map=fm)
        
        final_params, loss_history, lq_history = solver.run_experiment(problem, circuit_cfg, train_cfg)

        final_params_fm[fm] = final_params
        loss_history_fm[fm] = loss_history
        lq_history_fm[fm] = lq_history
        print()

    plotting.plot_results_fm(problem, circuit_cfg, final_params_fm, loss_history_fm, lq_history_fm,
                             feature_maps, num_points=500, save_dir=output_dir, show=False)  


if __name__ == "__main__":

    output_dir = f"Plots"

    """ODE_example_feature_maps(lamb=8.0, k=0.1, u_0=1.0, output_dir=output_dir, n_grid=20, steps=250, d_layers=5)
    ODE_example_feature_maps(lamb=20.0, k=0.1, u_0=1.0, output_dir=output_dir, n_grid=20, steps=250, d_layers=5)
    ODE_example_ansatz_depths(lamb=20.0, k=0.1, u_0=1.0, output_dir=output_dir, n_grid=50, steps=250)"""

    ODE_non_trivial_feature_maps(u_0=0.75, output_dir=output_dir, n_grid=100, steps=200, d_layers=5)