import tensorcircuit as tc
import jax.numpy as jnp
import jax

jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")

def phi_quantum_pfm(num_qubits, x):
    "Returns a 1D Jax array containing the rotation angle"
    "for each of the qubits phi(x) for the prduct feature map"

    return jnp.full((num_qubits,), jnp.arcsin(x)) # Faster execution

def phi_cheb_fm(num_qubits, x):
    "Returns a 1D Jax array containing the rotation angle"
    "for each of the qubits phi(x) for the Cheb feature map"

    return jnp.full((num_qubits,), 2.0 * jnp.arccos(x))

def phi_chebT_fm(num_qubits, x):
    "Returns a 1D Jax array containing the rotation angle"
    "for each of the qubits phi(x) for the Cheb Tower feature map"

    return 2.0 * jnp.arange(1, num_qubits + 1, dtype=jnp.float64) * jnp.arccos(x)

def EvEn_fm(num_qubits, x):
    "Returns a 1D Jax array containing the rotation angle"
    "for each of the qubits phi(x) for the Evolution-Enhanced feature map"

    return None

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
    "Adds a feature map to the QC for a certain"
    "number of qubits and the array with the angle values"

    for i in range(num_qubits):
        qc.ry(i, theta=phi[i])


def create_cnots(qc, qubit_range):
    "Creates an alternating CNOTs chain"

    max_qubit = max(qubit_range)
    min_qubit = min(qubit_range)
    
    for qubit in range(min_qubit, max_qubit, 2):
        qc.cx(qubit, qubit + 1)

    for qubit in range(min_qubit + 1, max_qubit, 2):
        qc.cx(qubit, qubit + 1)


def ansatz_block(qc, parameters, qubit_range, layer, depth_b):
    "Creates a layer for a variational circuit for"
    "a certain depth b in a certain qubit range"

    for b in range(depth_b):
        for qubit in qubit_range:
            rz1, rx, rz2 = parameters[layer, b, qubit]
            qc.rz(qubit, theta=rz1)
            qc.rx(qubit, theta=rx)
            qc.rz(qubit, theta=rz2)

        create_cnots(qc, qubit_range)


def qubits_registers(num_qubits, N_b, layer):
    "Given the number of qubits and N_b, creates the qubits registers"
    "for a certain circuit given some shift -> [[q0, q1, q2], [q3, q4, q5], [q6]]"

    shift = 0 if layer % 2 == 0 else N_b // 2
    registers = []

    # Top boundary block for shifted (odd) layers
    if shift > 0:
        registers.append(list(range(0, min(shift, num_qubits))))

    # Full blocks of width N_b, automatically trimmed at num_qubits
    for start in range(shift, num_qubits, N_b):
        registers.append(list(range(start, min(start + N_b, num_qubits))))

    return registers


def alternating_block_ansatz(qc, parameters, num_qubits, d_layers, depth_b, N_b):
    "Creates an Alternating Blocks Variational Circuit of d_layers with depth_b each"
    "for a certain input parameters, number of qubits and N_b"

    even_registers = qubits_registers(num_qubits, N_b, 0)
    odd_registers = qubits_registers(num_qubits, N_b, 1)

    for layer in range(d_layers):
        qc.barrier_instruction(*range(num_qubits)) # Creates quantum barrier across all qubits

        if layer % 2 == 0: # Even layer
            for qubit_range in even_registers:
                ansatz_block(qc, parameters, qubit_range, layer, depth_b)
        else: # Odd layer
            for qubit_range in odd_registers:
                ansatz_block(qc, parameters, qubit_range, layer, depth_b)

def hea_ansatz(qc, parameters, num_qubits, d_layers):
    "Creates a Hardware Efficient Variational Circuit of d_layers"
    "for a certain input parameters and number of qubits"

    qubit_range = list(range(num_qubits))

    for layer in range(d_layers):
        ansatz_block(qc, parameters, qubit_range, layer, depth_b=1)


def build_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b=1, N_b=3):
    "Builds a certain parametrized circuit with the product feature map and the"
    "alternatiin block quantum circuit"

    qc = tc.Circuit(num_qubits)
    apply_feature_map(qc, num_qubits, phi)
    if ansatz=="hea":
        hea_ansatz(qc, parameters, num_qubits, d_layers)
    elif ansatz=="aba":
        alternating_block_ansatz(qc, parameters, num_qubits, d_layers, depth_b, N_b)
    else:
        raise ValueError("Ansatz not valid")

    return qc


def evaluate_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b=1, N_b=3):
    "Evaluates the cost function from a certain parametrized circuit"

    qc = build_circuit(phi, num_qubits, parameters, d_layers, ansatz, depth_b, N_b)
    expval = sum(qc.expectation((tc.gates.z(), [j])) for j in range(num_qubits))

    return jnp.real(expval)