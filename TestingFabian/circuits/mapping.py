import jax.numpy as jnp
import tensorcircuit as tc


class Mappings:

    def __init__(self, num_qubits:int) -> None:
        self.num_qubits = num_qubits

    def product_angles(self, x:float) -> list:
        """
        Calculates the angles for the quantum featur map given by
        U(x) = prod_{i=0}^{n-1} R_y(arcsin(x))_i
        """
        angles = jnp.arcsin(x) * jnp.ones(self.num_qubits)
        return angles

    def evolution_enhanced_angles(self) -> list:
        pass

    def chebyshev_angles(self, x:float) -> list:
        """
        Calculates the angles for the chebyshev quantum featur map given by
        U(x) = prod_{i=1}^{n} R_y(2 * arccos(x))_i
        """
        angles = 2 * jnp.arccos(x) * jnp.ones(self.num_qubits)
        return angles
        
    def chebyshev_tower_angles(self, x:float) -> list:
        """
        Calculates the angles for the chebyshev tower quantum featur map given by
        U(x) = prod_{i=1}^{n} R_y(2* i *arccos(x))_i
        """
        angles = jnp.array([2 * i * jnp.arccos(x) for i in range(1, self.num_qubits + 1)])
        return angles

    def construct_qfm_circ(self, angles: list) -> tc.circuit:
        """
        Constructs the quantum feature map circuit given the angles
        """
        circ = tc.Circuit(self.num_qubits)
        for i in range(self.num_qubits):
            circ.ry(i, theta=angles[i])
        return circ