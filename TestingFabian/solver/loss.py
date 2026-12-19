import jax
import jax.numpy as jnp

from .derivations import Derivations


class Loss:
    def __init__(self, 
            derivations: Derivations, 
            diff_mode: str = "param_shift",
            bound_mode: str = "pinned"
        ) -> None:
        
        if diff_mode not in ["param_shift", "auto"]:
            raise ValueError("Invalid mode. Choose either 'param_shift' or 'auto'.")

        if bound_mode not in ["pinned", "floating", "optimized"]:
            raise ValueError("Invalid mode. Choose either 'pinned', 'floating', or 'optimized'")

        self.diff_mode = diff_mode
        self.bound_mode = bound_mode
        self.derivations = derivations
        self.cost_function = derivations.cost_function
        self.angle_function = derivations.angle_function
        self.num_qubits = derivations.num_qubits

    def evaluate_solution(self, thetas: list, x: int, boundary: float) -> float:
        
        f_x = self.cost_function(thetas, self.angle_function(x))

        if self.bound_mode == "floating":

            if boundary is None:
                raise ValueError("Floating mode requires a boundary value.")

            f_0 = self.cost_function(thetas, self.angle_function(0.0))

            f_x = f_x - f_0 + boundary

        return f_x

    def residual(self, 
            thetas:list, 
            x:list, 
            lam:float, 
            kappa: float,
            boundary: float|None = None
        ) -> float:
        """
        Implements the actual loss function where we use MSE as the distance measure
        -> Notice we need to do this for all training points (Hence x is given as a list)
        """
        
        x = jnp.asarray(x)
        # Again vecorizing hole loss implementation with jax
        def loss_i(i):
            if self.diff_mode == "param_shift":
                df_dx = self.derivations.first_derivative_psr(thetas, x[i])
            elif self.diff_mode == "auto":
                df_dx = self.derivations.first_derivative_auto(thetas, x[i])

            f_x = self.evaluate_solution(thetas, x[i], boundary)

            #return (df_dx + lam*f_x*(kappa + jnp.tan(lam*x[i])))**2

            c = jnp.cos(lam*x[i])
            s = jnp.sin(lam*x[i])

            return (c*df_dx + lam*f_x*(kappa*c + s))**2

        return jnp.mean(jax.vmap(loss_i)(jnp.arange(len(x))))

    def optimized_boundary(self):
        pass

    def pinned_boundary(self,
            thetas: list, 
            boundary: float
        ) -> float:
        """
        Same shit as for residual but now only for the boudary
        """
        
        return  (self.cost_function(thetas, self.angle_function(0.0)) - boundary)**2

    def total_loss(self, 
            thetas: list, 
            x: list, 
            lam: float, 
            kappa: float, 
            boundary: float, 
            weight: float = 1.0
        ) -> float:
        """
        Combines the residual and boundary loss to get the total loss function
        """

        res_loss = self.residual(thetas, x, lam, kappa, boundary)

        if self.bound_mode == "pinned":
            bnd_loss = self.pinned_boundary(thetas, boundary)

            return res_loss + weight * bnd_loss

        return res_loss

    # AI told me I need this for fancy speedUP, no idea what it does
    @jax.jit(static_argnames=("self", "analytical_sol"))
    def quality_loss(self, 
            thetas:list, 
            x:list, 
            analytical_sol: callable, 
            lam: float, 
            kappa: float, 
            boundary:float
        ) -> float:
        """
        To access the quality of the current solution, analog to the paper, we introduce
        the quality of the loss which compares the current solution to the analytical one
        """

        x = jnp.asarray(x)
        # Vectorizing analog to above for speedup
        def loss_i(i):
            f_x = self.evaluate_solution(thetas, x[i], boundary)
            f_analytical = analytical_sol(x[i], kappa, lam, boundary)

            return (f_x - f_analytical)**2

        return jnp.mean(jax.vmap(loss_i)(jnp.arange(len(x))))

    # We may add all the possible Analytical solutions of the differen DE here
    @staticmethod
    def _analytical_sol_A(
            x: float, 
            kappa:float, 
            lam: float, 
            boundary: float
        ) -> float:
        """
        Implementing the analytical solution for the ODE shown in ADD PAPER!!
        -> Note that boundary handling only works if boundary has the form of u(0) = u_0!

        Also not sure but I think the sol is incorrect in the paper but idk
        """
        
        f_analytical = jnp.exp(- kappa * lam * x) * jnp.cos(lam * x)*boundary

        return f_analytical

    @staticmethod
    def _analytical_sol_B() -> float:
        pass
        
