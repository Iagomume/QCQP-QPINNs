import jax
import jax.numpy as jnp
import pytest
import tensorcircuit as tc
from tensorcircuit import experimental as tce

import quantum_circuit as qcirc
import solver

# Run with: pytest -v test_solver.py

jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")


def make_params(d_layers, num_qubits, depth_b=1, seed=42):
    key = jax.random.key(seed)
    return jax.random.uniform(
        key,
        shape=(d_layers, depth_b, num_qubits, 3),
        minval=0.0,
        maxval=2.0 * jnp.pi,
    )


# ---------------------------------------------------------------------------
# 1. Loss & Physics (Exact Analytical Solution) Tests
# ---------------------------------------------------------------------------

def test_mse_loss_type():
    """MSE must be zero for identical inputs, non-negative, and symmetric."""
    a = jnp.array([1.0, -2.0, 3.5])
    b = jnp.array([1.0, -2.0, 3.5])
    c = jnp.array([0.0, 0.0, 0.5])

    assert jnp.allclose(solver.MSE_loss_type(a, b), 0.0, atol=1e-12)
    assert jnp.allclose(solver.MSE_loss_type(a, c), jnp.array([1.0, 4.0, 9.0]), atol=1e-12)
    assert jnp.allclose(solver.MSE_loss_type(a, c), solver.MSE_loss_type(c, a), atol=1e-12)


@pytest.mark.parametrize("lamb, k, u_0", [(8.0, 0.1, 1.0), (4.0, 0.25, 0.5), (2.0, 0.0, 2.0)])
def test_analytical_ode_solution_gives_zero_loss(lamb, k, u_0):
    """
    Exact solution of du/dx + lamb * u * (k + tan(lamb * x)) = 0 with u(0) = u_0 is:
        u(x) = u_0 * exp(-k * lamb * x) * cos(lamb * x)
    Plugging u(x) and u'(x) into the ODE residual and loss must yield 0.
    """
    x = jnp.linspace(0.0, 0.9, 20)
    u = u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)
    du_dx = -u_0 * lamb * jnp.exp(-k * lamb * x) * (k * jnp.cos(lamb * x) + jnp.sin(lamb * x))

    residual = solver.example_differential_eq(x, u, du_dx, lamb, k)
    loss = solver.loss_calculation(x, u, du_dx, lamb, k)

    assert jnp.allclose(residual, 0.0, atol=1e-12)
    assert jnp.isclose(loss, 0.0, atol=1e-24)


def test_nonzero_loss_for_wrong_function():
    """A constant non-zero function does not solve the ODE and must have positive loss."""
    x = jnp.linspace(0.0, 0.9, 20)
    f_wrong = jnp.ones_like(x)
    df_wrong = jnp.zeros_like(x)

    loss = solver.loss_calculation(x, f_wrong, df_wrong, lamb=8.0, k=0.1)
    assert jnp.isfinite(loss)
    assert float(loss) > 1.0


# ---------------------------------------------------------------------------
# 2. Inner Derivative: TensorCircuit PSR vs. JAX Autodiff & Manual Shift
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x_val", [-0.6, 0.0, 0.45, 0.8])
def test_psr_matches_jax_grad_and_manual_shift(x_val):
    """
    Verifies that parameter_shift_grad_v2 + chain rule matches both JAX autodiff
    w.r.t. scalar x and the explicit manual +/- pi/2 shift rule.
    Assumes evaluate_circuit defaults to depth_b=1, N_b=3.
    """
    num_qubits, d_layers, depth_b, N_b = 4, 2, 1, 3
    params = make_params(d_layers, num_qubits, depth_b=depth_b)
    phi = qcirc.phi_quantum_pfm(num_qubits, x_val)
    dphi_dx = 1.0 / jnp.sqrt(1.0 - x_val**2)

    # 1. TensorCircuit parameter_shift_grad_v2 + chain rule
    psr_fn = tce.parameter_shift_grad_v2(qcirc.evaluate_circuit, argnums=0)
    df_dphi_tc = psr_fn(phi, num_qubits, params, d_layers)
    df_dx_tc_psr = jnp.sum(df_dphi_tc) * dphi_dx

    # 2. Direct JAX autodiff w.r.t. scalar x
    def f_of_x(x):
        return qcirc.evaluate_circuit(
            qcirc.phi_quantum_pfm(num_qubits, x), num_qubits, params, d_layers
        )

    df_dx_jax = jax.grad(f_of_x)(x_val)

    # 3. Explicit manual parameter-shift rule
    def eval_with_qubit_shift(shift_qubit, shift_amount):
        shifted_phi = phi.at[shift_qubit].add(shift_amount)
        return qcirc.evaluate_circuit(shifted_phi, num_qubits, params, d_layers, depth_b, N_b)

    shift_sum = sum(
        0.5 * (eval_with_qubit_shift(j, jnp.pi / 2) - eval_with_qubit_shift(j, -jnp.pi / 2))
        for j in range(num_qubits)
    )
    df_dx_manual_psr = dphi_dx * shift_sum

    assert jnp.isclose(df_dx_tc_psr, df_dx_jax, atol=1e-12)
    assert jnp.isclose(df_dx_tc_psr, df_dx_manual_psr, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Training Loop Tests (Both Autodiff and Full PSR Modes)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_psr", [False, True])
def test_training_reduces_loss_and_updates_parameters(use_psr):
    """Both autodiff and full PSR modes must update parameters and reduce ODE loss."""
    num_qubits, d_layers = 4, 2
    init_params = make_params(d_layers, num_qubits, seed=42)
    x_values = jnp.linspace(0.0, 0.9, 10)
    steps = 10

    final_params, loss_history = solver.training(
        steps=steps,
        parameters=init_params,
        num_qubits=num_qubits,
        d_layers=d_layers,
        x_values=x_values,
        lamb=8.0,
        k=0.1,
        u_0=1.0,
        learning_rate=0.025,
        use_psr=use_psr,
    )

    assert final_params.shape == init_params.shape
    assert jnp.all(jnp.isfinite(final_params))
    assert not jnp.allclose(final_params, init_params)

    assert len(loss_history) == steps
    assert all(isinstance(val, float) and jnp.isfinite(val) for val in loss_history)
    assert loss_history[-1] < loss_history[0]


def test_psr_and_autodiff_training_match():
    """
    Full nested PSR (use_psr=True) and JAX autodiff (use_psr=False) must produce
    identical parameter updates and loss trajectories to machine precision.
    Catches missing boundary-shift gradients (-df_dtheta[0]) or chain-rule mismatches.
    """
    num_qubits, d_layers = 4, 2
    init_params = make_params(d_layers, num_qubits, seed=42)
    x_values = jnp.linspace(0.0, 0.9, 8)
    steps = 5

    params_ad, hist_ad = solver.training(
        steps, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, 1.0,
        learning_rate=0.025, use_psr=False,
    )
    params_psr, hist_psr = solver.training(
        steps, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, 1.0,
        learning_rate=0.025, use_psr=True,
    )

    assert jnp.allclose(params_ad, params_psr, atol=1e-12)
    assert jnp.allclose(jnp.array(hist_ad), jnp.array(hist_psr), atol=1e-12)


@pytest.mark.parametrize("use_psr", [False, True])
def test_training_is_deterministic(use_psr):
    """Two training runs with identical initial parameters must produce identical results."""
    num_qubits, d_layers = 4, 2
    init_params = make_params(d_layers, num_qubits, seed=7)
    x_values = jnp.linspace(0.0, 0.9, 8)

    params_a, hist_a = solver.training(
        5, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, 1.0, use_psr=use_psr
    )
    params_b, hist_b = solver.training(
        5, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, 1.0, use_psr=use_psr
    )

    assert jnp.allclose(params_a, params_b, atol=1e-12)
    assert jnp.allclose(jnp.array(hist_a), jnp.array(hist_b), atol=1e-12)


def test_zero_learning_rate_leaves_parameters_unchanged():
    """Verify learning_rate is properly wired: lr=0.0 must not modify parameters or loss."""
    num_qubits, d_layers = 4, 2
    init_params = make_params(d_layers, num_qubits, seed=99)
    x_values = jnp.linspace(0.0, 0.9, 10)

    final_params, loss_history = solver.training(
        5, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, 1.0,
        learning_rate=0.0, use_psr=False,
    )

    assert jnp.allclose(final_params, init_params, atol=1e-12)
    assert jnp.allclose(jnp.array(loss_history), loss_history[0], atol=1e-12)


def test_floating_boundary_condition_exact_after_training():
    """With floating boundary handling, the shifted solution must satisfy f(x_0) == u_0 exactly."""
    num_qubits, d_layers = 4, 2
    u_0 = 1.0
    init_params = make_params(d_layers, num_qubits, seed=12)
    x_values = jnp.linspace(0.0, 0.9, 10)

    final_params, _ = solver.training(
        10, init_params, num_qubits, d_layers, x_values, 8.0, 0.1, u_0, use_psr=False
    )

    phi_values = jnp.array([qcirc.phi_quantum_pfm(num_qubits, x_i) for x_i in x_values])
    batch_fx = jax.vmap(qcirc.evaluate_circuit, in_axes=(0, None, None, None))
    f_raw = batch_fx(phi_values, num_qubits, final_params, d_layers)
    f_shifted = u_0 - f_raw[0] + f_raw

    assert jnp.isclose(f_shifted[0], u_0, atol=1e-12)


def test_training_converges_on_smooth_ode():
    """
    On a lower-frequency ODE (lamb=2.0) well within the Product Feature Map's expressivity,
    training should substantially reduce the loss and closely track the analytical solution.
    """
    num_qubits, d_layers = 4, 3
    lamb, k, u_0 = 1.5, 0.1, 1.0
    init_params = make_params(d_layers, num_qubits, seed=42)
    x_values = jnp.linspace(0.0, 0.9, 15)

    final_params, loss_history = solver.training(
        steps=150,
        parameters=init_params,
        num_qubits=num_qubits,
        d_layers=d_layers,
        x_values=x_values,
        lamb=lamb,
        k=k,
        u_0=u_0,
        learning_rate=0.05,
        use_psr=False,
    )

    phi_values = jnp.array([qcirc.phi_quantum_pfm(num_qubits, x_i) for x_i in x_values])
    batch_fx = jax.vmap(qcirc.evaluate_circuit, in_axes=(0, None, None, None))
    f_raw = batch_fx(phi_values, num_qubits, final_params, d_layers)
    f_pred = (u_0 - f_raw[0]) + f_raw
    u_exact = u_0 * jnp.exp(-k * lamb * x_values) * jnp.cos(lamb * x_values)

    assert loss_history[-1] < 0.05
    assert jnp.mean((f_pred - u_exact) ** 2) < 1e-2