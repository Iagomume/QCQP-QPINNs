"""Hardware-efficient and alternating-block circuits."""

# Iago | TestingIago/quantum_circuit.py
def create_cnots(qc, qubit_range):
    """Apply the even and odd CNOT sublayers."""

    max_qubit = max(qubit_range)
    min_qubit = min(qubit_range)

    for qubit in range(min_qubit, max_qubit, 2):
        qc.cx(qubit, qubit + 1)

    for qubit in range(min_qubit + 1, max_qubit, 2):
        qc.cx(qubit, qubit + 1)


def ansatz_block(qc, parameters, qubit_range, layer, depth_b):
    """Apply depth_b rotation and entangling layers within one block."""

    for b in range(depth_b):
        for qubit in qubit_range:
            rz1, rx, rz2 = parameters[layer, b, qubit]
            qc.rz(qubit, theta=rz1)
            qc.rx(qubit, theta=rx)
            qc.rz(qubit, theta=rz2)

        create_cnots(qc, qubit_range)


def qubits_registers(num_qubits, N_b, layer):
    """Partition the qubit register, shifting odd layers and trimming both ends."""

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
    """Alternate unshifted and shifted blocks across d_layers."""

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
    """Apply d_layers full-width hardware-efficient blocks."""

    qubit_range = list(range(num_qubits))

    for layer in range(d_layers):
        ansatz_block(qc, parameters, qubit_range, layer, depth_b=1)
