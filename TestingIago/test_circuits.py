import jax
import jax.numpy as jnp
import pytest
import tensorcircuit as tc
from tensorcircuit import experimental as tce

import quantum_circuit as qcirc

# Run with: pytest -v

# Configure 64-bit JAX backend for all tests
jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")


def make_params(d_layers, depth_b, num_qubits, seed=42):
    key = jax.random.key(seed)
    return jax.random.uniform(
        key,
        shape=(d_layers, depth_b, num_qubits, 3),
        minval=0.0,
        maxval=2.0 * jnp.pi,
    )


def total_magnetization(qc, num_qubits):
    return jnp.real(sum(qc.expectation_ps(z=[j]) for j in range(num_qubits)))


# ---------------------------------------------------------------------------
# 1. Product Feature Map (phi_quantum_pfm & quantum_pfm) Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_qubits", [1, 2, 4, 6])
@pytest.mark.parametrize("x_i", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_phi_quantum_pfm_shape_and_values(num_qubits, x_i):
    """phi_quantum_pfm must return a 1D array of length num_qubits filled with arcsin(x_i)."""
    phi = qcirc.phi_quantum_pfm(num_qubits, x_i)

    assert phi.shape == (num_qubits,)
    assert jnp.all(jnp.isfinite(phi))
    assert jnp.allclose(phi, jnp.arcsin(x_i), atol=1e-12)


@pytest.mark.parametrize("num_qubits", [1, 2, 4, 6])
@pytest.mark.parametrize("x_i", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_pfm_valid_state(num_qubits, x_i):
    """State must be normalized with no NaNs across the full domain [-1, 1]."""
    qc = tc.Circuit(num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, x_i)
    qcirc.quantum_pfm(qc, num_qubits, phi)
    state = qc.state()

    assert state.shape == (2**num_qubits,)
    assert jnp.all(jnp.isfinite(state))
    assert jnp.isclose(jnp.linalg.norm(state), 1.0, atol=1e-12)


@pytest.mark.parametrize("num_qubits", [1, 4, 6])
def test_pfm_zero_input_is_identity(num_qubits):
    """At x = 0, arcsin(0) = 0, so the circuit should leave |0...0> unchanged."""
    qc = tc.Circuit(num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, 0.0)
    qcirc.quantum_pfm(qc, num_qubits, phi)
    state = qc.state()

    expected = jnp.zeros(2**num_qubits, dtype=jnp.complex128).at[0].set(1.0)
    assert jnp.allclose(state, expected, atol=1e-12)


@pytest.mark.parametrize("num_qubits", [2, 4])
def test_pfm_x_equals_one_superposition(num_qubits):
    """At x = 1, Ry(arcsin(1)) = Ry(pi/2) prepares the uniform |+...+> state."""
    qc = tc.Circuit(num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, 1.0)
    qcirc.quantum_pfm(qc, num_qubits, phi)
    state = qc.state()

    expected = jnp.ones(2**num_qubits, dtype=jnp.complex128) / jnp.sqrt(2**num_qubits)
    assert jnp.allclose(state, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Alternating Block Ansatz (ABA) Geometry & Edge-Case Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "num_qubits, N_b",
    [
        (4, 2),  # Evenly divisible, even N_b
        (6, 3),  # Evenly divisible, odd N_b (Fig. 5b in paper)
        (5, 2),  # Remainder of 1, even N_b
        (5, 3),  # Remainder of 2, odd N_b
        (7, 3),  # Remainder of 1, odd N_b
        (7, 4),  # Remainder of 3, even N_b
        (4, 4),  # Single full-width block (N_b == N)
        (3, 2),  # Minimal multi-block register
    ],
)
@pytest.mark.parametrize("d_layers", [1, 2, 3])
@pytest.mark.parametrize("depth_b", [1, 2])
def test_aba_geometry_and_normalization(num_qubits, N_b, d_layers, depth_b):
    """Checks all divisible/non-divisible (N, N_b) splits, shifted layers, and depths."""
    params = make_params(d_layers, depth_b, num_qubits)
    qc = tc.Circuit(num_qubits)
    qcirc.alternating_block_ansatz(qc, params, num_qubits, d_layers, depth_b, N_b)
    state = qc.state()

    assert state.shape == (2**num_qubits,)
    assert jnp.all(jnp.isfinite(state))
    assert jnp.isclose(jnp.linalg.norm(state), 1.0, atol=1e-12)


@pytest.mark.parametrize("num_qubits, N_b", [(6, 3), (5, 2), (7, 4)])
def test_aba_zero_params_preserves_zero_state(num_qubits, N_b):
    """Zero rotation angles + CNOTs acting on |0...0> must leave |0...0> unchanged."""
    d_layers, depth_b = 2, 2
    params = jnp.zeros((d_layers, depth_b, num_qubits, 3))
    qc = tc.Circuit(num_qubits)
    qcirc.alternating_block_ansatz(qc, params, num_qubits, d_layers, depth_b, N_b)
    state = qc.state()

    expected = jnp.zeros(2**num_qubits, dtype=jnp.complex128).at[0].set(1.0)
    assert jnp.allclose(state, expected, atol=1e-12)


def test_aba_non_trivial_evolution():
    """Random parameters should genuinely evolve the state away from |0...0>."""
    num_qubits, d_layers, depth_b, N_b = 6, 2, 1, 3
    params = make_params(d_layers, depth_b, num_qubits)
    qc = tc.Circuit(num_qubits)
    qcirc.alternating_block_ansatz(qc, params, num_qubits, d_layers, depth_b, N_b)

    prob_zero = jnp.abs(qc.state()[0]) ** 2
    assert prob_zero < 0.99


# ---------------------------------------------------------------------------
# 3. End-to-End JAX Compatibility: grad (x and theta), jit, vmap
# ---------------------------------------------------------------------------

def test_end_to_end_jax_grad_jit_vmap():
    """Verifies nested differentiation, JIT compilation, and vmap over x_values."""
    num_qubits, d_layers, depth_b, N_b = 6, 2, 1, 3
    params = make_params(d_layers, depth_b, num_qubits)

    def f_model(x, theta):
        qc = tc.Circuit(num_qubits)
        phi = qcirc.phi_quantum_pfm(num_qubits, x)
        qcirc.quantum_pfm(qc, num_qubits, phi)
        qcirc.alternating_block_ansatz(qc, theta, num_qubits, d_layers, depth_b, N_b)
        return total_magnetization(qc, num_qubits)

    x_test = 0.5

    # 1. JIT matches eager execution
    val_eager = f_model(x_test, params)
    val_jit = jax.jit(f_model)(x_test, params)
    assert jnp.isclose(val_eager, val_jit, atol=1e-12)

    # 2. Analytic df/dx via jax.grad matches central finite difference
    df_dx = jax.grad(f_model, argnums=0)(x_test, params)
    eps = 1e-6
    df_dx_fd = (f_model(x_test + eps, params) - f_model(x_test - eps, params)) / (2 * eps)
    assert jnp.isfinite(df_dx)
    assert jnp.isclose(df_dx, df_dx_fd, atol=1e-5)

    # 3. Outer gradient w.r.t. theta (nested inside a dummy ODE residual loss)
    def dummy_loss(theta, x_grid):
        f_vec = jax.vmap(f_model, in_axes=(0, None))(x_grid, theta)
        df_vec = jax.vmap(jax.grad(f_model, argnums=0), in_axes=(0, None))(x_grid, theta)
        return jnp.mean((df_vec - f_vec) ** 2)

    x_grid = jnp.linspace(0.0, 0.9, 10)
    loss_val, grads = jax.jit(jax.value_and_grad(dummy_loss))(params, x_grid)

    assert jnp.isfinite(loss_val)
    assert grads.shape == params.shape
    assert jnp.all(jnp.isfinite(grads))
    # Catches indexing bugs where entire layers/qubits in `params` are never used
    assert jnp.any(jnp.abs(grads) > 1e-8)


@pytest.mark.parametrize("num_qubits, N_b", [(6, 3), (5, 3), (7, 4)])
def test_all_qubits_receive_parameter_gradients(num_qubits, N_b):
    """Ensures no qubit is accidentally skipped in the ABA boundary/shifted blocks."""
    d_layers, depth_b = 2, 1
    params = make_params(d_layers, depth_b, num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, 0.4)

    def f_model(theta):
        qc = tc.Circuit(num_qubits)
        qcirc.quantum_pfm(qc, num_qubits, phi)
        qcirc.alternating_block_ansatz(qc, theta, num_qubits, d_layers, depth_b, N_b)
        return total_magnetization(qc, num_qubits)

    grads = jax.grad(f_model)(params)
    # Check across the 3 gates [Rz, Rx, Rz] per qubit (final Rz before Z-measurement can have 0 grad)
    grad_norms_per_qubit = jnp.linalg.norm(grads, axis=-1)
    assert jnp.all(grad_norms_per_qubit > 1e-10)


# ---------------------------------------------------------------------------
# 4. evaluate_circuit & Parameter-Shift Rule Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_qubits, N_b", [(4, 2), (6, 3), (5, 3)])
@pytest.mark.parametrize("x_i", [-0.9, -0.5, 0.0, 0.5, 0.9])
def test_evaluate_circuit_scalar_real_and_bounded(num_qubits, N_b, x_i):
    """Output must be a finite real scalar within [-num_qubits, +num_qubits]."""
    d_layers, depth_b = 2, 1
    params = make_params(d_layers, depth_b, num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, x_i)

    val = qcirc.evaluate_circuit(phi, num_qubits, params, d_layers, depth_b, N_b)

    assert jnp.ndim(val) == 0
    assert not jnp.iscomplexobj(val)
    assert jnp.isfinite(val)
    assert -num_qubits - 1e-12 <= float(val) <= num_qubits + 1e-12


@pytest.mark.parametrize("num_qubits, N_b", [(4, 2), (6, 3), (5, 3)])
def test_evaluate_circuit_known_analytical_limits(num_qubits, N_b):
    """
    With zero ansatz angles:
      - x = 0.0 prepares |0...0>, invariant under CNOTs -> <sum Z_j> = +N.
      - x = 1.0 prepares |+...+>, invariant under CNOTs -> <sum Z_j> = 0.
    """
    d_layers, depth_b = 4, 1
    zero_params = jnp.zeros((d_layers, depth_b, num_qubits, 3))

    phi_zero = qcirc.phi_quantum_pfm(num_qubits, 0.0)
    phi_one = qcirc.phi_quantum_pfm(num_qubits, 1.0)

    val_zero = qcirc.evaluate_circuit(phi_zero, num_qubits, zero_params, d_layers, depth_b, N_b)
    val_one = qcirc.evaluate_circuit(phi_one, num_qubits, zero_params, d_layers, depth_b, N_b)

    assert jnp.isclose(val_zero, float(num_qubits), atol=1e-12)
    assert jnp.isclose(val_one, 0.0, atol=1e-12)


def test_evaluate_circuit_matches_build_circuit():
    """evaluate_circuit must match manual total-magnetization readout of build_circuit."""
    num_qubits, d_layers, depth_b, N_b = 6, 4, 1, 3
    params = make_params(d_layers, depth_b, num_qubits)
    phi = qcirc.phi_quantum_pfm(num_qubits, 0.5)

    qc = qcirc.build_circuit(phi, num_qubits, params, d_layers, depth_b, N_b)
    expected = total_magnetization(qc, num_qubits)
    actual = qcirc.evaluate_circuit(phi, num_qubits, params, d_layers, depth_b, N_b)

    assert jnp.isclose(actual, expected, atol=1e-12)


def test_evaluate_circuit_jit_and_vmap():
    """Verifies evaluate_circuit compiles under jax.jit and vectorizes across phi_values."""
    num_qubits, d_layers, depth_b, N_b = 6, 4, 1, 3
    params = make_params(d_layers, depth_b, num_qubits)
    x_values = jnp.linspace(0.0, 0.9, 10)
    phi_values = jnp.array([qcirc.phi_quantum_pfm(num_qubits, x_i) for x_i in x_values])

    eval_jit = jax.jit(qcirc.evaluate_circuit, static_argnums=(1, 3, 4, 5))
    eval_vmap = jax.jit(
        jax.vmap(qcirc.evaluate_circuit, in_axes=(0, None, None, None, None, None)),
        static_argnums=(1, 3, 4, 5),
    )

    single_eager = qcirc.evaluate_circuit(phi_values[3], num_qubits, params, d_layers, depth_b, N_b)
    single_jit = eval_jit(phi_values[3], num_qubits, params, d_layers, depth_b, N_b)
    batch_vals = eval_vmap(phi_values, num_qubits, params, d_layers, depth_b, N_b)

    assert jnp.isclose(single_eager, single_jit, atol=1e-12)
    assert batch_vals.shape == x_values.shape
    assert jnp.all(jnp.isfinite(batch_vals))
    assert jnp.isclose(batch_vals[3], single_eager, atol=1e-12)


def test_evaluate_circuit_gradients_and_nested_diff():
    """Checks df/dphi via PSR vs jax.grad, chain-rule df/dx vs finite differences, and nested ODE diff."""
    num_qubits, d_layers, depth_b, N_b = 6, 4, 1, 3
    params = make_params(d_layers, depth_b, num_qubits)
    x_i = 0.5
    phi = qcirc.phi_quantum_pfm(num_qubits, x_i)

    # 1. df/dphi via PSR matches jax.grad
    df_dphi_jax = jax.grad(qcirc.evaluate_circuit, argnums=0)(
        phi, num_qubits, params, d_layers, depth_b, N_b
    )
    psr_fn = tce.parameter_shift_grad_v2(qcirc.evaluate_circuit, argnums=0)
    df_dphi_psr = psr_fn(phi, num_qubits, params, d_layers, depth_b, N_b)

    assert df_dphi_psr.shape == (num_qubits,)
    assert jnp.all(jnp.isfinite(df_dphi_psr))
    assert jnp.allclose(df_dphi_psr, df_dphi_jax, atol=1e-12)

    # 2. Chain-rule df/dx matches central finite difference in x
    df_dx = jnp.sum(df_dphi_psr) * (1.0 / jnp.sqrt(1.0 - x_i**2))
    eps = 1e-6
    f_plus = qcirc.evaluate_circuit(
        qcirc.phi_quantum_pfm(num_qubits, x_i + eps), num_qubits, params, d_layers, depth_b, N_b
    )
    f_minus = qcirc.evaluate_circuit(
        qcirc.phi_quantum_pfm(num_qubits, x_i - eps), num_qubits, params, d_layers, depth_b, N_b
    )
    df_dx_fd = (f_plus - f_minus) / (2 * eps)

    assert jnp.isfinite(df_dx)
    assert jnp.isclose(df_dx, df_dx_fd, atol=1e-5)

    # 3. Nested gradient: d/d(params) of an ODE residual loss using PSR inside vmap + jit
    x_grid = jnp.linspace(0.0, 0.9, 10)
    phi_grid = jnp.array([qcirc.phi_quantum_pfm(num_qubits, x) for x in x_grid])
    dphi_dx_grid = 1.0 / jnp.sqrt(1.0 - x_grid**2)

    def dummy_ode_loss(theta):
        f_vec = jax.vmap(
            qcirc.evaluate_circuit, in_axes=(0, None, None, None, None, None)
        )(phi_grid, num_qubits, theta, d_layers, depth_b, N_b)
        df_dphi_vec = jax.vmap(
            psr_fn, in_axes=(0, None, None, None, None, None)
        )(phi_grid, num_qubits, theta, d_layers, depth_b, N_b)
        df_vec = jnp.sum(df_dphi_vec, axis=-1) * dphi_dx_grid
        return jnp.mean((df_vec - f_vec) ** 2)

    loss_val, grads = jax.jit(jax.value_and_grad(dummy_ode_loss))(params)

    assert jnp.isfinite(loss_val)
    assert grads.shape == params.shape
    assert jnp.all(jnp.isfinite(grads))
    assert jnp.any(jnp.abs(grads) > 1e-8)