import tensorcircuit as tc

from .mapping import Mappings
from .vqe import VQE

K = tc.set_backend("jax")

class DQC:

    def __init__(self, num_qubits:int, depth_vqe:int, depth_alternating:int, nb:int =3) -> None:
        """
        Note: Setting nb = num_qubits will result in the hardware efficient encoding (I.e. no block encoding)
        """

        self.num_qubits = num_qubits
        self.depth_vqe = depth_vqe
        self.nb = nb
        self.depth_alternating = depth_alternating

        self.mappings = Mappings(num_qubits)
        self.vqe = VQE(num_qubits)

    def dqc_bare_circuit(self, thetas: list, angles: list) -> tc.circuit:
        """
        thetas: list of parameters for the VQE ansatz
        x: input data for the feature map

        Bare DQC circuit without any measurements or cost function applied
        -> Can then be later used to compute individual costfunctions
        """

        # Create Circ and append feature map
        circ = self.mappings.construct_qfm_circ(angles)

        # Append VQE ansatz
        circ.append(self.vqe.alternating_ansatz(self.depth_vqe, self.depth_alternating, thetas, nb= self.nb))

        return circ

    def dqc_costfunction_tot_magnetization(self, thetas: list, angles: list) -> float:
        """
        Returns the total magnetization given by sum Z_i as the cost function
        """

        dqc_bare = self.dqc_bare_circuit(thetas, angles)

        # Compute expectation value of the total magnetization
        z_vals = K.stack([
                K.real(dqc_bare.expectation([tc.gates.z(), [i]]))
                for i in range(self.num_qubits)
            ])

        return sum(z_vals)

    def dqc_costfunction_spin_glass(self):
        pass

    def dqc_costfunction_ising(self):
        pass