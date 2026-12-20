"""Iago's feature maps and Fabian's analytical angle derivatives."""

import jax.numpy as jnp


# Iago | TestingIago/quantum_circuit.py
def phi_quantum_pfm(num_qubits, x):
    """Product encoding."""

    return jnp.full((num_qubits,), jnp.arcsin(x))


def phi_cheb_fm(num_qubits, x):
    """Chebyshev encoding."""

    return jnp.full((num_qubits,), 2.0 * jnp.arccos(x))


def phi_chebT_fm(num_qubits, x):
    """Chebyshev tower encoding."""

    return 2.0 * jnp.arange(1, num_qubits + 1, dtype=jnp.float64) * jnp.arccos(x)


def get_feature_map(name):
    """Looks up the classical angle-encoding function phi(num_qubits, x) by name."""
    FEATURE_MAPS = {
        "Prod": phi_quantum_pfm,
        "Cheb": phi_cheb_fm,
        "ChebT": phi_chebT_fm,
    }
    if name not in FEATURE_MAPS:
        raise ValueError(f"Unknown feature map '{name}'. Available: {list(FEATURE_MAPS)}")
    return FEATURE_MAPS[name]


def apply_feature_map(qc, num_qubits, phi):
    """Apply one RY rotation per input angle."""

    for i in range(num_qubits):
        qc.ry(i, theta=phi[i])


# Fabian | TestingFabian/solver/derivations.py
def angle_derivative(name, num_qubits, x):
    """Analytical dphi/dx for the manual parameter-shift calculation."""
    if name == "Prod":
        dtheta_dx_pm = 1/jnp.sqrt(1 - x**2)
        return jnp.full((num_qubits,), dtheta_dx_pm)
    if name == "Cheb":
        dtheta_dx_ch = -2/jnp.sqrt(1 - x**2)
        return jnp.full((num_qubits,), dtheta_dx_ch)
    if name == "ChebT":
        dtheta_dx_ch_tower = -2 * jnp.arange(1, num_qubits + 1)/jnp.sqrt(1 - x**2)
        return dtheta_dx_ch_tower
    raise ValueError(f"Unknown feature map '{name}'")
