"""
Comprehensive verification and convergence-diagnostic suite for the QPINN codebase.

Run with:
    python test_experiment.py
"""

import inspect
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tensorcircuit import experimental as tce

import quantum_circuit as qcirc
import odes
import solver
import plotting
from experiments import CircuitConfig, TrainConfig

jax.config.update("jax_enable_x64", True)


# =============================================================================
# Helpers (handles both 6-arg and 7-arg evaluate_circuit signatures cleanly)
# =============================================================================

_EVAL_PARAMS = set(inspect.signature(qcirc.evaluate_circuit).parameters)


def call_evaluate_circuit(phi_i, params, cfg):
    if "ansatz" in _EVAL_PARAMS:
        return qcirc.evaluate_circuit(
            phi_i, cfg.num_qubits, params, cfg.d_layers, cfg.ansatz, cfg.depth_b, cfg.N_b
        )
    return qcirc.evaluate_circuit(
        phi_i, cfg.num_qubits, params, cfg.d_layers, cfg.depth_b, cfg.N_b
    )


def make_tan_ode(lamb=8.0, k=0.1, u_0=1.0, x_values=None):
    if x_values is None:
        x_values = jnp.linspace(0.0, 0.9, 20)

    def residual(x, f_x, dfdx):
        return dfdx + lamb * f_x * (k + jnp.tan(lamb * x))

    def analytical_sol(x):
        return u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)

    return odes.ODEProblem(
        name=f"tan_ode_lam{lamb}_k{k}",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=analytical_sol,
    )


def make_inhomogeneous_ode(lamb=8.0, k=0.1, u_0=1.0, x_values=None):
    if x_values is None:
        x_values = jnp.linspace(0.0, 0.9, 20)

    def residual(x, f_x, dfdx):
        return dfdx + k * lamb * f_x + lamb * u_0 * jnp.exp(-k * lamb * x) * jnp.sin(lamb * x)

    def analytical_sol(x):
        return u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)

    return odes.ODEProblem(
        name=f"inhom_ode_lam{lamb}_k{k}",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=analytical_sol,
    )


def chebyshev_lobatto_grid(a, b, M):
    """Chebyshev-Lobatto nodes on [a, b] (preserves exact endpoints a and b)."""
    k = jnp.arange(M, dtype=jnp.float64)
    return 0.5 * (a + b) - 0.5 * (b - a) * jnp.cos(jnp.pi * k / (M - 1))


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =============================================================================
# PART 1: PROGRAMMING & MATHEMATICAL VERIFICATION
# =============================================================================

def test_feature_maps_and_derivatives():
    """Verifies phi(x) shapes, 1-indexing of ChebT, and exact dphi/dx against analytical formulas."""
    N = 6
    x_val = 0.37
    inv_sqrt = 1.0 / jnp.sqrt(1.0 - x_val**2)

    expected = {
        "Prod": (
            jnp.full((N,), jnp.arcsin(x_val)),
            jnp.full((N,), inv_sqrt),
        ),
        "Cheb": (
            jnp.full((N,), 2.0 * jnp.arccos(x_val)),
            jnp.full((N,), -2.0 * inv_sqrt),
        ),
        "ChebT": (
            2.0 * jnp.arange(1, N + 1, dtype=jnp.float64) * jnp.arccos(x_val),
            -2.0 * jnp.arange(1, N + 1, dtype=jnp.float64) * inv_sqrt,
        ),
    }

    for fm, (exp_phi, exp_dphi) in expected.items():
        phi_fn = qcirc.get_feature_map(fm)
        phi = phi_fn(N, x_val)
        dphi = jax.jacfwd(phi_fn, argnums=1)(N, x_val)
        assert phi.shape == (N,), f"{fm}: expected shape ({N},), got {phi.shape}"
        assert jnp.allclose(phi, exp_phi, atol=1e-12), f"{fm} phi mismatch:\n{phi}\nvs\n{exp_phi}"
        assert jnp.allclose(dphi, exp_dphi, atol=1e-12), f"{fm} dphi/dx mismatch:\n{dphi}\nvs\n{exp_dphi}"

    print("[PASS] 1. Feature maps (Prod, Cheb, ChebT) and dphi/dx match analytical formulas.")


def test_circuit_gradients_and_active_params():
    """Checks AD vs. finite difference vs. PSR for df/dphi, and ensures no dead/clamped layers."""
    cfg = CircuitConfig(num_qubits=4, d_layers=5, depth_b=1, N_b=2, feature_map="ChebT")
    params = solver.make_params(cfg.d_layers, cfg.num_qubits, cfg.depth_b, seed=7)
    phi_fn = qcirc.get_feature_map(cfg.feature_map)
    phi_0 = phi_fn(cfg.num_qubits, 0.42)

    def eval_fn(phi_i, p):
        return call_evaluate_circuit(phi_i, p, cfg)

    # 1) AD vs central finite difference vs PSR for df/dphi
    grad_ad = jax.grad(eval_fn, argnums=0)(phi_0, params)
    grad_psr = tce.parameter_shift_grad_v2(eval_fn, argnums=0)(phi_0, params)

    eps = 1e-6
    grad_fd = []
    for i in range(cfg.num_qubits):
        e = jnp.zeros(cfg.num_qubits).at[i].set(eps)
        grad_fd.append((eval_fn(phi_0 + e, params) - eval_fn(phi_0 - e, params)) / (2.0 * eps))
    grad_fd = jnp.array(grad_fd)

    err_fd = float(jnp.max(jnp.abs(grad_ad - grad_fd)))
    err_psr = float(jnp.max(jnp.abs(grad_ad - grad_psr)))
    assert err_fd < 1e-7, f"AD vs FD mismatch: {err_fd}"
    assert err_psr < 1e-10, f"AD vs PSR mismatch: {err_psr}"

    # 2) Every layer must have non-zero gradient (catches silent JAX out-of-bounds clamping)
    grad_theta = jax.grad(eval_fn, argnums=1)(phi_0, params)
    layer_norms = [float(jnp.linalg.norm(grad_theta[l])) for l in range(cfg.d_layers)]
    assert all(n > 1e-8 for n in layer_norms), f"Dead/unused layer detected! Norms: {layer_norms}"

    print(
        f"[PASS] 2. Circuit gradients verified (|AD-FD|={err_fd:.1e}, |AD-PSR|={err_psr:.1e}); "
        f"all {cfg.d_layers} layers active."
    )


def test_ode_residuals_and_boundary_consistency():
    """Verifies exact solution gives ~0 residual and evaluate_solution enforces u(x_0) = u_0."""
    x_vals = jnp.linspace(0.0, 0.9, 20)
    for prob in [make_tan_ode(x_values=x_vals), make_inhomogeneous_ode(x_values=x_vals)]:
        u_vals = prob.analytical_sol(x_vals)
        du_vals = jax.vmap(jax.grad(prob.analytical_sol))(x_vals)
        res = prob.residual_fn(x_vals, u_vals, du_vals)
        max_res = float(jnp.max(jnp.abs(res)))
        assert max_res < 1e-10, f"{prob.name} exact solution residual too large: {max_res}"

    cfg = CircuitConfig(num_qubits=4, d_layers=2, depth_b=1, N_b=2, feature_map="ChebT")
    params = solver.make_params(cfg.d_layers, cfg.num_qubits, cfg.depth_b, seed=0)
    prob = make_tan_ode(x_values=x_vals)
    f_eval = plotting.evaluate_solution(x_vals, prob, cfg, params)
    bc_err = float(jnp.abs(f_eval[0] - prob.u_0))
    assert bc_err < 1e-12, f"Floating boundary violated in evaluate_solution: |f(0)-u_0|={bc_err}"

    print(f"[PASS] 3. Analytical ODE residuals < 1e-10; evaluate_solution enforces f(x_0)=u_0.")


def test_ad_vs_psr_training_parity():
    """Runs 1 training step with AD vs PSR and confirms identical loss and parameter update."""
    prob = make_inhomogeneous_ode(x_values=jnp.linspace(0.0, 0.9, 6))
    cfg = CircuitConfig(num_qubits=3, d_layers=2, depth_b=1, N_b=2, feature_map="Cheb")
    t_ad = TrainConfig(steps=1, learning_rate=0.02, use_psr=False, seed=11)
    t_psr = TrainConfig(steps=1, learning_rate=0.02, use_psr=True, seed=11)

    p_ad, loss_ad, lq_ad = solver.run_experiment(prob, cfg, t_ad)
    p_psr, loss_psr, lq_psr = solver.run_experiment(prob, cfg, t_psr)

    loss_diff = abs(loss_ad[0] - loss_psr[0])
    param_diff = float(jnp.max(jnp.abs(p_ad - p_psr)))
    assert loss_diff < 1e-10, f"AD vs PSR loss mismatch: {loss_diff}"
    assert param_diff < 1e-7, f"AD vs PSR parameter update mismatch: {param_diff}"

    warn = " (Note: PSR branch returns NaN for lq_history)" if np.isnan(lq_psr[0]) else ""
    print(f"[PASS] 4. 1-step AD vs PSR exact parity (dLoss={loss_diff:.1e}, dTheta={param_diff:.1e}){warn}.")


# =============================================================================
# PART 2: CONVERGENCE DIAGNOSTICS FOR CHEB & CHEBT
# =============================================================================

def diag_1_pole_and_grid_audit():
    """Quantifies how close each grid gets to the tan(8x) poles and the resulting L_F(0) spike."""
    section("DIAGNOSTIC 1: POLE PROXIMITY & INITIAL LOSS FLOOR ON tan(8x)")
    lamb = 8.0
    poles = [np.pi / (2 * lamb), 3 * np.pi / (2 * lamb)]
    print(f"tan(8x) vertical asymptotes on [0, 0.9]: x1 = {poles[0]:.5f}, x2 = {poles[1]:.5f}\n")

    grids = {
        "Uniform M=20 (paper)": jnp.linspace(0.0, 0.9, 20),
        "Uniform M=21": jnp.linspace(0.0, 0.9, 21),
        "Uniform M=35": jnp.linspace(0.0, 0.9, 35),
        "Chebyshev-Lobatto M=20": chebyshev_lobatto_grid(0.0, 0.9, 20),
        "Chebyshev-Lobatto M=30": chebyshev_lobatto_grid(0.0, 0.9, 30),
    }

    print(f"{'Grid':26s} | {'Min dist to pole':>16s} | {'max |8*tan(8x)|':>15s} | {'LF(0) if f(x)~1':>15s}")
    print("-" * 80)
    for name, xg in grids.items():
        x_np = np.asarray(xg)
        dists = np.min(np.abs(x_np[:, None] - np.array(poles)[None, :]), axis=1)
        min_d = float(np.min(dists))
        tan_term = lamb * np.abs(np.tan(lamb * x_np))
        max_tan = float(np.max(tan_term))
        lf_if_one = float(np.mean((lamb * (0.1 + np.tan(lamb * x_np))) ** 2))
        print(f"{name:26s} | {min_d:16.5f} | {max_tan:15.2f} | {lf_if_one:15.1f}")


def diag_2_supervised_expressivity():
    """Directly fits u(x) with MSE (no ODE) to separate circuit expressivity from ODE traps."""
    section("DIAGNOSTIC 2: PURE EXPRESSIVITY TEST (SUPERVISED FIT TO u(x), NO ODE)")
    x_vals = jnp.linspace(0.0, 0.9, 40)
    u_exact = jnp.exp(-0.8 * x_vals) * jnp.cos(8.0 * x_vals)

    for fm in ["Prod", "Cheb", "ChebT"]:
        cfg = CircuitConfig(num_qubits=6, d_layers=5, depth_b=1, N_b=3, feature_map=fm)
        params = solver.make_params(cfg.d_layers, cfg.num_qubits, cfg.depth_b, seed=42)
        phi_fn = qcirc.get_feature_map(fm)
        phi = jax.vmap(phi_fn, in_axes=(None, 0))(cfg.num_qubits, x_vals)
        batch_eval = jax.vmap(lambda p_i, th: call_evaluate_circuit(p_i, th, cfg), in_axes=(0, None))

        opt = optax.adam(0.02)
        opt_state = opt.init(params)

        def loss_fn(th):
            f_raw = batch_eval(phi, th)
            f_vals = (1.0 - f_raw[0]) + f_raw
            return jnp.mean((f_vals - u_exact) ** 2)

        @jax.jit
        def step(th, st):
            val, g = jax.value_and_grad(loss_fn)(th)
            upd, st = opt.update(g, st)
            return optax.apply_updates(th, upd), st, val

        for _ in range(250):
            params, opt_state, mse = step(params, opt_state)

        print(f"  {fm:6s} | Final supervised MSE (L_Q): {float(mse):.2e}")


def run_ablation_solver(problem, cfg, steps=250, lr=0.01, seed=42, bc_mode="floating", eta=50.0):
    """Lightweight local solver to test BC modes (floating / stop_grad / pinned) without editing solver.py."""
    x_values = problem.x_values
    u_0 = problem.u_0
    u_exact = problem.analytical_sol(x_values)
    params = solver.make_params(cfg.d_layers, cfg.num_qubits, cfg.depth_b, seed=seed)

    phi_fn = qcirc.get_feature_map(cfg.feature_map)
    phi = jax.vmap(phi_fn, in_axes=(None, 0))(cfg.num_qubits, x_values)
    dphi_dx = jax.vmap(jax.jacfwd(phi_fn, argnums=1), in_axes=(None, 0))(cfg.num_qubits, x_values)

    def eval_single(phi_i, th):
        return call_evaluate_circuit(phi_i, th, cfg)

    batch_vg = jax.vmap(jax.value_and_grad(eval_single, argnums=0), in_axes=(0, None))
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    def loss_fn(th):
        f_raw, df_dphi = batch_vg(phi, th)
        df_dx = jnp.sum(df_dphi * dphi_dx, axis=1)

        if bc_mode == "floating":
            f_vals = (u_0 - f_raw[0]) + f_raw
            loss_bc = 0.0
        elif bc_mode == "floating_stop_grad":
            f_b = jax.lax.stop_gradient(u_0 - f_raw[0])
            f_vals = f_b + f_raw
            loss_bc = 0.0
        elif bc_mode == "pinned":
            f_vals = f_raw
            loss_bc = eta * (f_vals[0] - u_0) ** 2
        else:
            raise ValueError(bc_mode)

        res = problem.residual_fn(x_values, f_vals, df_dx)
        loss_ode = jnp.mean(res ** 2)
        return loss_ode + loss_bc, (loss_ode, f_vals)

    @jax.jit
    def train_step(th, st):
        (_, (loss_ode, f_vals)), g = jax.value_and_grad(loss_fn, has_aux=True)(th)
        upd, st = opt.update(g, st)
        th = optax.apply_updates(th, upd)
        lq = jnp.mean((f_vals - u_exact) ** 2)
        return th, st, loss_ode, lq

    lf_hist, lq_hist = [], []
    for _ in range(steps):
        params, opt_state, lf, lq = train_step(params, opt_state)
        lf_hist.append(float(lf))
        lq_hist.append(float(lq))

    # Dense evaluation to detect pole-bounce (true minimum on [0.25, 0.50] is -0.73)
    x_mid = jnp.linspace(0.25, 0.50, 40)
    phi_mid = jax.vmap(phi_fn, in_axes=(None, 0))(cfg.num_qubits, x_mid)
    f_mid_raw = jax.vmap(eval_single, in_axes=(0, None))(phi_mid, params)
    f_0_raw = eval_single(phi[0], params)
    f_mid = f_mid_raw if bc_mode == "pinned" else (u_0 - f_0_raw) + f_mid_raw
    f0_val = float(f_0_raw) if bc_mode == "pinned" else float(u_0)
    min_mid = float(jnp.min(f_mid))

    if abs(f0_val - u_0) > 0.15:
        status = f"BC DRIFT (f(0)={f0_val:.2f})"
    elif min_mid > -0.10:
        status = f"BOUNCED (min={min_mid:+.2f})"
    elif lq_hist[-1] < 1e-3:
        status = "CONVERGED"
    else:
        status = f"DRIFT/UNDERFIT (min={min_mid:+.2f})"

    return lf_hist[0], lf_hist[-1], lq_hist[-1], status


def diag_3_bc_and_ode_ablation():
    """Tests BC modes, grids, and ODE formulations head-to-head on Cheb and ChebT."""
    section("DIAGNOSTIC 3: BOUNDARY CONDITION, GRID & ODE FORMULATION ABLATION")

    scenarios = [
        ("tan(8x) | Unif M=20 | floating", make_tan_ode(x_values=jnp.linspace(0.0, 0.9, 20)), "floating", 0.0),
        ("tan(8x) | Unif M=20 | float+stopgrad", make_tan_ode(x_values=jnp.linspace(0.0, 0.9, 20)), "floating_stop_grad", 0.0),
        ("tan(8x) | Unif M=20 | pinned eta=5", make_tan_ode(x_values=jnp.linspace(0.0, 0.9, 20)), "pinned", 5.0),
        ("tan(8x) | Unif M=20 | pinned eta=100", make_tan_ode(x_values=jnp.linspace(0.0, 0.9, 20)), "pinned", 100.0),
        ("tan(8x) | ChebNodes M=20 | floating", make_tan_ode(x_values=chebyshev_lobatto_grid(0.0, 0.9, 20)), "floating", 0.0),
        ("tan(8x) | ChebNodes M=30 | pinned 100", make_tan_ode(x_values=chebyshev_lobatto_grid(0.0, 0.9, 30)), "pinned", 100.0),
        ("Inhomog | Unif M=20 | floating", make_inhomogeneous_ode(x_values=jnp.linspace(0.0, 0.9, 20)), "floating", 0.0),
    ]

    header = f"{'Scenario':38s} | {'FM':5s} | {'LF_0':>7s} | {'LF_250':>7s} | {'LQ_250':>8s} | Diagnosis"
    print(header)
    print("-" * len(header))

    for label, prob, bc_mode, eta in scenarios:
        for fm in ["Cheb", "ChebT"]:
            cfg = CircuitConfig(num_qubits=6, d_layers=5, depth_b=1, N_b=3, feature_map=fm)
            lf0, lff, lqf, status = run_ablation_solver(
                prob, cfg, steps=250, lr=0.01, seed=42, bc_mode=bc_mode, eta=eta
            )
            print(f"{label:38s} | {fm:5s} | {lf0:7.1f} | {lff:7.3f} | {lqf:8.2e} | {status}")


def diag_4_lr_and_seed_sweep():
    """Checks whether Cheb / ChebT convergence on tan(8x) is blocked by learning rate or seed."""
    section("DIAGNOSTIC 4: LEARNING RATE & SEED SENSITIVITY ON tan(8x) (Unif M=20, floating)")
    prob = make_tan_ode(x_values=jnp.linspace(0.0, 0.9, 20))

    print(f"{'FM':5s} | {'lr':>5s} | {'seed':>4s} | {'LF_0':>7s} | {'LF_250':>7s} | {'LQ_250':>8s} | Diagnosis")
    print("-" * 72)
    for fm in ["Cheb", "ChebT"]:
        cfg = CircuitConfig(num_qubits=6, d_layers=5, depth_b=1, N_b=3, feature_map=fm)
        for lr in [0.005, 0.02, 0.05]:
            for seed in [0, 42]:
                lf0, lff, lqf, status = run_ablation_solver(
                    prob, cfg, steps=250, lr=lr, seed=seed, bc_mode="floating"
                )
                print(f"{fm:5s} | {lr:5.3f} | {seed:4d} | {lf0:7.1f} | {lff:7.3f} | {lqf:8.2e} | {status}")


if __name__ == "__main__":
    t0 = time.perf_counter()

    section("PART 1: CODE & MATH VERIFICATION")
    test_feature_maps_and_derivatives()
    test_circuit_gradients_and_active_params()
    test_ode_residuals_and_boundary_consistency()
    test_ad_vs_psr_training_parity()

    diag_1_pole_and_grid_audit()
    diag_2_supervised_expressivity()
    diag_3_bc_and_ode_ablation()
    diag_4_lr_and_seed_sweep()

    print(f"\nCompleted full verification & diagnostic suite in {time.perf_counter() - t0:.1f} s.")