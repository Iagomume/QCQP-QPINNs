import math

import tensorcircuit as tc


class VQE:

    def __init__(self, num_qubits:int) -> None:
        self.num_qubits = num_qubits

    def alternating_ansatz(self, depth_vqe: int, depth_alternating:int, thetas: list, nb:int = 3) -> tc.circuit:
        """
        nb: qubit width of the individual blocks
        """

        # Getting properties needed for block structure
        num_blocks = math.ceil(self.num_qubits / nb)
        shift = math.floor(nb / 2)
        apply_shift = 0

        # Creating Circ and qubit range check
        q_idx_rng = [i for i in range(self.num_qubits)]
        master_circ = tc.Circuit(self.num_qubits)

        for curr_depth in range(depth_alternating):

            if apply_shift == 0:
                # Create Even VQAs which do not use filling blocks
                for i in range(num_blocks):
                    block_thetas = thetas[:, curr_depth, i * nb : (i + 1) * nb, :]
                    outer_qubit = (i + 1)*nb - 1
                    if outer_qubit in q_idx_rng:
                        curr_circ = self.std_vqe_block(nb, depth_vqe, block_thetas)
                        master_circ.append(curr_circ, indices=list(range(i * nb, (i+1) * nb)))
                    else:
                        inv_qbts = outer_qubit - (self.num_qubits - 1)
                        curr_circ = self.std_vqe_block(nb - inv_qbts, depth_vqe, block_thetas)
                        master_circ.append(curr_circ, indices=list(range(i * nb, (i+1) * nb - inv_qbts)))

            else:
                # Add upper filling block
                circ_upper = self.std_vqe_block(shift, depth_vqe, thetas[:, curr_depth, :shift, :])
                master_circ.append(circ_upper, indices=list(range(shift)))

                # Create Odd VQAs
                for i in range(math.ceil((self.num_qubits - shift) / nb)):

                    block_thetas = thetas[:, curr_depth, shift + i * nb : shift + (i + 1) * nb, :]
                    outer_qubit = shift + (i + 1)*nb - 1

                    if outer_qubit in q_idx_rng:
                        curr_circ = self.std_vqe_block(nb, depth_vqe, block_thetas)
                        master_circ.append(curr_circ, indices=list(range(shift + (i * nb), shift + ((i + 1) * nb))))

                    else:
                        # Calc remaining qubits
                        remaining = self.num_qubits - (shift + i * nb)

                        # Add lower filling block
                        circ_lower = self.std_vqe_block(remaining, depth_vqe, block_thetas)
                        master_circ.append(circ_lower, indices=list(range(self.num_qubits - remaining, self.num_qubits)))

            # Resetting Shift and add barrier for better visuals
            master_circ.barrier_instruction(*range(self.num_qubits))
            apply_shift = (apply_shift + 1) % 2

        return master_circ
        
    def std_vqe_block(self, num_qubits: int, depth: int, thetas: list) -> tc.Circuit:
        """
        Implements one VQE Block we here do the following:
        
        1) Check if the number of angles given correspond to the
        required angles given by 3 * depth
        2) Implement the R_z R_x R_z Rotations
        3) Implement the CX Gates needed
        """

        # Check Conditions
        if thetas.shape != (depth, num_qubits, 3):
            raise ValueError(
                f"Expected angle shape {(depth, num_qubits, 3)}, but we got {thetas.shape}"
            )

        circ = tc.Circuit(num_qubits)

        # Outer it loop
        for i in range(depth):

            rot_circ = tc.Circuit(num_qubits)
            # Z Layer
            for j in range(0,num_qubits, 1):
                # Essentially we need to subtract start qubit here for the num_qubit dimension
                # since thetas do not care about starting qubit!
                rot_circ.rz(j, theta = thetas[i, j, 0])
            # X Layer
            for j in range(0,num_qubits, 1):
                rot_circ.rx(j, theta = thetas[i, j, 1])
            # Z Layer
            for j in range(0,num_qubits, 1):
                rot_circ.rz(j, theta = thetas[i, j, 2])

            # Adding Rot and CX Layers to base circ (CX only if num qubits > 1)
            circ.append(rot_circ)
            if num_qubits > 1:
                circ.append(self._cx_chain(num_qubits))

        return circ

    @staticmethod
    def _cx_chain(num_qubits) -> tc.circuit:

        circ = tc.Circuit(num_qubits)

        for curr_idx in range(0, num_qubits - 1, 2):
            circ.cx(curr_idx, curr_idx+1)    
        for curr_idx in range(1, num_qubits - 1, 2):
            circ.cx(curr_idx, curr_idx+1)

        return circ