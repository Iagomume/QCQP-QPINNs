"""Quantum model with explicit (d_layers, depth_b, num_qubits, 3) parameters."""

import jax
import jax.numpy as jnp
import tensorcircuit as tc

from ..config import CircuitConfig
from ..solver.differentiation import quantum_batch
from .ansatz import alternating_block_ansatz, hea_ansatz
from .feature_maps import apply_feature_map, get_feature_map
from .evolution import apply_evolution, build_evolution_unitary


# Iago | TestingIago/solver.py
def make_params(d_layers, num_qubits, depth_b=1, seed=42, init_dtype="float64"):
    key = jax.random.key(seed)
    return jax.random.uniform( # Creates uniform parameter distribution for 3 gates of each qubit in each depth-d
        key,
        shape=(d_layers, depth_b, num_qubits, 3),
        minval=0.0,
        maxval=2.0 * jnp.pi,
        dtype=init_dtype,
    ).astype(jnp.float64)


# Iago | TestingIago/quantum_circuit.py
def build_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b=1, N_b=3, evol_unitary=None):
    # Fabian's shape check, using the shared parameter order.
    expected = (d_layers, depth_b, num_qubits, 3)
    if parameters.shape != expected:
        raise ValueError(f"Expected parameter shape {expected}, got {parameters.shape}")
    if phi.shape != (num_qubits,):
        raise ValueError("Expected one feature angle per qubit")
    qc = tc.Circuit(num_qubits)
    apply_feature_map(qc, num_qubits, phi)
    if evol_unitary is not None:
        apply_evolution(qc, num_qubits, evol_unitary)
    if ansatz == "hea":
        hea_ansatz(qc, parameters, num_qubits, d_layers)
    elif ansatz == "aba":
        alternating_block_ansatz(qc, parameters, num_qubits, d_layers, depth_b, N_b)
    else:
        raise ValueError("Ansatz not valid")

    return qc


def evaluate_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b=1, N_b=3, evol_unitary=None):
    """Total magnetization, sum of the individual Z expectation values."""
    qc = build_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b, N_b, evol_unitary)
    expval = sum(qc.expectation((tc.gates.z(), [j])) for j in range(num_qubits))
    return jnp.real(expval)


# Fabian | TestingFabian/circuits/dqc.py
class DQC:
    def __init__(self, config: CircuitConfig):
        self.config = config
        self.phi_fm = get_feature_map(config.feature_map)
        self.evol_unitary = (
            build_evolution_unitary(config.evolution, config.num_qubits, config.evolution_time, config.evolution_seed)
            ) if config.evolution is not None else None

    def initialize_parameters(self, seed=42, init_dtype="float64"):
        c = self.config
        return make_params(c.d_layers, c.num_qubits, c.depth_b, seed, init_dtype)

    def dqc_bare_circuit(self, angles, thetas):
        c = self.config
        return build_circuit(angles, c.num_qubits, thetas, c.d_layers,
                             c.ansatz, c.depth_b, c.N_b, evol_unitary=self.evol_unitary)

    def dqc_costfunction_tot_magnetization(self, angles, thetas):
        c = self.config
        return evaluate_circuit(angles, c.num_qubits, thetas, c.d_layers,
                                c.ansatz, c.depth_b, c.N_b, evol_unitary=self.evol_unitary)

    def evaluate(self, thetas, x):
        angles = self.phi_fm(self.config.num_qubits, x)
        return self.dqc_costfunction_tot_magnetization(angles, thetas)

    def prepare_batch(self, x_values, diff_mode):
        return quantum_batch(self.dqc_costfunction_tot_magnetization, self.config, x_values, diff_mode)

    def value_and_derivative(self, parameters, x, diff_mode="autodiff"):
        """Evaluate the raw circuit and input derivative at one or more points."""
        x = jnp.asarray(x, dtype=jnp.float64)
        batch = self.prepare_batch(x.ravel(), diff_mode)
        f_raw, df_dx = batch(parameters)
        return f_raw.reshape(x.shape), df_dx.reshape(x.shape)
