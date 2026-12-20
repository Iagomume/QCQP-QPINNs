import jax
import jax.numpy as jnp
import optax

from .loss import Loss


class Trainer:

    def __init__(self, 
            loss: Loss, 
            learning_rate: float, 
            num_iterations: int
        ) -> None:

        # Intilize params
        self.loss = loss
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.optimizer = optax.adam(learning_rate=learning_rate)

    def initialize_parameters(self, seed: int = 42):

        # Initilize random theta parameters for VQE
        d_vqe = self.loss.derivations.dqc.depth_vqe
        d_alternating = self.loss.derivations.dqc.depth_alternating
        num_qubits = self.loss.derivations.num_qubits
        key = jax.random.key(seed)
        thetas = jax.random.uniform(key, (d_vqe, d_alternating, num_qubits, 3), minval=0.0, maxval=2*jnp.pi)

        # Initlize Adams internal memory
        opt_state = self.optimizer.init(thetas)

        return thetas, opt_state

    def loss_gradient(self,
            thetas: list,
            x: list,
            lam: float,
            kappa: float,
            boundary: float,
            weight: float = 1.0
        ):
        
        # Calculate current Loss-Function value and all graidents (with respect to the indvidual thetas)
        loss_and_grad = jax.value_and_grad(self.loss.total_loss, argnums=0)
        loss_val, gradients = loss_and_grad(thetas, x, lam, kappa, boundary, weight)

        return loss_val, gradients

    # Again AI told me this is good for speedup
    @jax.jit(static_argnames=("self",))
    def train_step(self, 
            thetas: list, 
            x: list, 
            lam: float, 
            kappa: float, 
            boundary: float, 
            weight: float, 
            opt_state
        ):

        # First, calculate new values on the basis of current gradients
        # aka gradients show which is the best direction to "turn the knobs"
        # with respect to the angles theta which is given to the optimizer to
        # return the new angle values
        curr_los, curr_gradients = self.loss_gradient(thetas, x, lam, kappa, boundary, weight)
        updates, new_opt_state = self.optimizer.update(curr_gradients, opt_state, thetas)
        
        # Apply updates to Adam
        new_thetas = optax.apply_updates(thetas, updates)
        
        return new_thetas, new_opt_state, curr_los

    def train(self, 
            x: list,
            lam: float, 
            kappa: float, 
            boundary: float, 
            weight: float = 1.0, 
            seed: int = 42
        ):

        # Initilize initial starting state and create list for loss histry
        thetas, opt_state = self.initialize_parameters(seed)
        loss_history = []
        q_loss_history = []

        # Iteration over num_:iteration training steps
        for i in range(self.num_iterations):

            # Perform Opt step
            new_thetas, new_opt_state, curr_loss = self.train_step(
                thetas, x, lam, kappa, boundary, weight, opt_state
            )

            # Calc curr quality loss
            curr_ql = self.loss.quality_loss(new_thetas, x, self.loss._analytical_sol_A, lam, kappa, boundary)

            # Save new values
            thetas = new_thetas
            opt_state = new_opt_state

            # Add losses to history
            q_loss_history.append(curr_ql)
            loss_history.append(curr_loss)

        return thetas, opt_state, loss_history, q_loss_history

