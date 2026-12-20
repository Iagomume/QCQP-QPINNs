import jax
import jax.numpy as jnp
from circuits.dqc import DQC
from tensorcircuit.experimental import parameter_shift_grad


class Derivations:

    def __init__(self, dqc: DQC, angle_type: str = "product_angles") -> None:

        if angle_type not in {"product_angles", "chebyshev_angles", "chebyshev_tower_angles"}:
            raise ValueError("Not correct Angle Type selected")

        if angle_type == "product_angles":
            self.angle_function = dqc.mappings.product_angles
        elif angle_type == "chebyshev_angles":
            self.angle_function = dqc.mappings.chebyshev_angles
        elif angle_type == "chebyshev_tower_angles":
            self.angle_function = dqc.mappings.chebyshev_tower_angles

        self.dqc = dqc
        self.cost_function = dqc.dqc_costfunction_tot_magnetization
        self.num_qubits = dqc.num_qubits

    def first_derivative_auto(self, thetas:list, x:float) -> float:
        """
        Computes the first derivitive of the Cost function by using automatic differentiation
        -> Tensor Circuit: Differentation of the Cost Function with respect to the angles
        -> Jax: Differentiation of the angle function with respect to x
        """

        # TensorCircuit Differenitation of the Cost Function
        angles = self.angle_function(x)
        dF_dangles = parameter_shift_grad(lambda a: self.cost_function(thetas, a))(angles)
        dangles_dx = jax.jacfwd(self.angle_function)(x)

        # Chain Rule to get dF/dx
        dF_dx = jnp.dot(dF_dangles, dangles_dx)

        return dF_dx

    def second_derivative_auto(self) -> float:
        pass

    def first_derivative_psr(self, thetas: list, x: float) -> float:
        """
        Manual Calculation of the first derivative of the Cost function using the parameter shift rule
        -> Parameter shift: Differnetiation of F with respect to the angles
        -> Build in differnetiation of the angles with respect to x (Dependent on the prodcut map used!)
        """

        # Deriviatives of the indiviudal angle functions (Note how tower needs to be a list)
        dtheta_dx_pm = 1/jnp.sqrt(1 - x**2)
        dtheta_dx_ch = -2/jnp.sqrt(1 - x**2)
        dtheta_dx_ch_tower = jnp.asarray([-2 * i/jnp.sqrt(1 - x**2) for i in range(1, self.num_qubits + 1)])

        # Parameter Shift Rule for the Cost Function
        angles = self.angle_function(x)

        # Define individual contributions per theta parameter
        # -> Get batched by jax
        def contribution(i):

            angles_plus = angles.at[i].add(jnp.pi/2)
            angles_minus = angles.at[i].add(-jnp.pi/2)

            F_plus = self.cost_function(thetas, angles_plus)
            F_minus = self.cost_function(thetas, angles_minus)

            dF_dtheta_i = 0.5 * (F_plus - F_minus)

            # Chain Rule to get dF/dx
            if self.angle_function == self.dqc.mappings.product_angles:
                dF_dx = dF_dtheta_i * dtheta_dx_pm
            elif self.angle_function == self.dqc.mappings.chebyshev_angles:
                dF_dx = dF_dtheta_i * dtheta_dx_ch
            elif self.angle_function == self.dqc.mappings.chebyshev_tower_angles:
                dF_dx = dF_dtheta_i * dtheta_dx_ch_tower[i]
        
            return dF_dx

        return jnp.sum(jax.vmap(contribution)(jnp.arange(self.num_qubits)))
    
    def second_derivative_psr(self) -> float:
        pass