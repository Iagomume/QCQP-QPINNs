import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

_I = jnp.eye(2, dtype=jnp.complex128)
_X = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
_Z = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)

def _embed_ops(num_qubits, op_map):
    """Builds a 2^N x 2^N operator from {qubit_index: 2x2_matrix}."""
    mats = [op_map.get(q, _I) for q in range(num_qubits)]
    out = mats[0]
    for m in mats[1:]:
        out = jnp.kron(out, m)
    return out


def ising_hamiltonian(num_qubits, evol_seed=0):
    """Nearest-neighbor transverse-field Ising Hamiltonian (open boundaries)."""
    key_j, key_h = jax.random.split(jax.random.key(evol_seed))
    # 1.0 - U([0, 1)) samples from the half-open interval (0, 1]
    J = 1.0 - jax.random.uniform(key_j, minval=0.0, maxval=1.0, dtype=jnp.float64)
    h = 1.0 - jax.random.uniform(key_h, minval=0.0, maxval=1.0, dtype=jnp.float64)

    dim = 1 << num_qubits
    H = jnp.zeros((dim, dim), dtype=jnp.complex128)

    for j in range(num_qubits):
        H = H + h * _embed_ops(num_qubits, {j: _X})
    for j in range(num_qubits - 1):
        H = H - J * _embed_ops(num_qubits, {j: _Z, j + 1: _Z})

    return H


def heisenberg_hamiltonian(num_qubits, evol_seed = 0):
    raise NotImplementedError("Heisenberg evolution is not implemented yet.")


def get_evolution(name):
    """Looks up an evolution Hamiltoninan by name."""
    EVOLUTIONS = {
        "ising": ising_hamiltonian,
        "heisenberg": heisenberg_hamiltonian,
    }
    if name not in EVOLUTIONS:
        raise ValueError(f"Unknown evolution '{name}'. Available: {list(EVOLUTIONS)}")
    return EVOLUTIONS[name]


def build_evolution_unitary(name, num_qubits, evol_time, evol_seed=0):
    """Precomputes the dense 2^N x 2^N evolution unitary exp(-i * H * evol_time)."""
    H = get_evolution(name)(num_qubits, evol_seed)
    return expm(-1j * evol_time * H).astype(jnp.complex128)


def apply_evolution(qc, num_qubits, evol_unitary):
    """Applies a precomputed N-qubit evolution unitary to the circuit."""
    qc.any(*range(num_qubits), unitary=evol_unitary)