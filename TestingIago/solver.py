from tensorcircuit import experimental as tce
import jax
import jax.numpy as jnp
import optax

import quantum_circuit as qcirc

def make_params(d_layers, num_qubits, depth_b=1, seed=42):
    key = jax.random.key(seed)
    return jax.random.uniform( # Creates uniform parameter distribution for 3 gates of each qubit in each depth-d
        key,
        shape=(d_layers, depth_b, num_qubits, 3),
        minval=0.0,
        maxval=2.0 * jnp.pi,
    )


def compute_L_q(f_x, u_exact):
    "Computes the L_q loss for a certain training step if the"
    "exact solution exists, otherwise it returns Nan"

    return jnp.mean((f_x - u_exact) ** 2) if u_exact is not None else jnp.nan


def MSE_loss_type(a, b):
    "Returns the loss tyoe corresponding to the mean square error"

    return (a - b)**2


def loss_calculation(x, f_x, dfdx, problem):
    "Calculates the loss funciton using the vectorized function"
    "and its derivatives, also adding the boundary conditions"

    F = problem.residual_fn(x, f_x, dfdx)

    return jnp.mean(MSE_loss_type(F, 0))


def run_experiment(problem, circuit_cfg, train_cfg):
    "Performs the training using the Adam optimizer"

    x_values = problem.x_values
    u_0 = problem.u_0
    num_qubits = circuit_cfg.num_qubits
    d_layers = circuit_cfg.d_layers
    ansatz = circuit_cfg.ansatz
    depth_b = circuit_cfg.depth_b
    N_b = circuit_cfg.N_b

    parameters = make_params(d_layers, num_qubits, depth_b, train_cfg.seed) # Set all the parameters randomly uniformely distributed
    optimizer = optax.adam(train_cfg.learning_rate)
    opt_state = optimizer.init(parameters) # Creates zeros structure matching parameters

    phi_fm = qcirc.get_feature_map(circuit_cfg.feature_map) # Get phi from corresponding feature map
    phi = jax.vmap(phi_fm, in_axes=(None, 0))(num_qubits, x_values) # Compute phi values for each qubit for each x_i
    dphi_dx = jax.vmap(jax.jacfwd(phi_fm, argnums=1), in_axes=(None, 0))(num_qubits, x_values) # Perfrom dphi/dx automatically with jax.jacfwd for each qubit for each x_i

    u_exact = problem.analytical_sol(x_values) if problem.analytical_sol is not None else None # Precompute exact solution if existing

    def eval_circuit(phi_i, params):
        "Single evaluation of the circuit"
        return qcirc.evaluate_circuit(phi_i, num_qubits, params, d_layers, ansatz, depth_b, N_b)

    if train_cfg.use_psr:
        params_shape = parameters.shape
        psr_fn = tce.parameter_shift_grad_v2(eval_circuit, argnums=0) # Perform PSR for the QC with respect to angles phi

        def calc_df_dx(phi_i, dphi_dx_i, params):
            "Returns a single scalar output of df_dx"
            df_dphi_i = psr_fn(phi_i, params) # Evaluate first derivative
            return jnp.dot(df_dphi_i, dphi_dx_i) # Perfrom chain rule

        def f_of_flat_theta(flat_params, phi_i):
            "Take 1D flattened parameters and return value of f_raw"
            return eval_circuit(phi_i, flat_params.reshape(params_shape))

        def dfdx_of_flat_theta(flat_params, phi_i, dphi_dx_i):
            "Take 1D flattened parameters and return value of dfdx"
            return calc_df_dx(phi_i, dphi_dx_i, flat_params.reshape(params_shape))
        
        psr_f_raw = tce.parameter_shift_grad_v2(f_of_flat_theta, argnums=0) # Perform PSR for f_raw (f(x_i) with no initial conditions) with respect to the parameters theta
        psr_df_dx = tce.parameter_shift_grad_v2(dfdx_of_flat_theta, argnums=0) # Perform PSR for dfdx with respect to the parameters theta

        # Perform mapping of function and first derivative of circuit
        batch_f = jax.vmap(eval_circuit, in_axes=(0, None))
        batch_df_dx = jax.vmap(calc_df_dx, in_axes=(0, 0, None))
        batch_df_dtheta = jax.vmap(psr_f_raw, in_axes=(None, 0))
        batch_ddfdx_dtheta = jax.vmap(psr_df_dx, in_axes=(None, 0, 0))

        loss_val_and_grad = jax.value_and_grad(loss_calculation, argnums=(1, 2)) # Computes analytical derivative of any Loss function with respect to f and f' and also returns value of loss

        def train_step(parameters, opt_state):
            "updates the set of parameters form an input state for one step of the training"
            "using a certain optimizer, reutrns the new parameters, the opt state and the loss value"

            flat_params = parameters.reshape(-1) # Flatten the paramters into a 1D shape

            # Compute the specific values for all parameters
            f_raw = batch_f(phi, parameters)
            df_dx = batch_df_dx(phi, dphi_dx, parameters)
            df_dtheta_raw = batch_df_dtheta(flat_params, phi)
            ddfdx_dtheta = batch_ddfdx_dtheta(flat_params, phi, dphi_dx)

            f_x = (u_0 - f_raw[0]) + f_raw # Total function with intial conitions
            df_dtheta = df_dtheta_raw - df_dtheta_raw[0]
            loss, (dLoss_df, dLoss_ddfdx) = loss_val_and_grad(x_values, f_x, df_dx, problem)

            dLoss_dtheta = (
                jnp.tensordot(dLoss_df, df_dtheta, axes=(0, 0))
                + jnp.tensordot(dLoss_ddfdx, ddfdx_dtheta, axes=(0, 0))
                ).reshape(params_shape) # Computes the dL/dtheta using chain rule and reshaping it to 4D

            updates, opt_state = optimizer.update(dLoss_dtheta, opt_state) # Computes step change of the parameters (Delta theta)
            new_parameters = optax.apply_updates(parameters, updates) # Apply Delta theta to old parameters to get new ones

            return new_parameters, opt_state, loss, compute_L_q(f_x, u_exact)
    else:
        # Using JAX reverse-mode automatic differentiation to perferom the derivatives in a simulated noiseless setting (same as in paper)
        batch_val_and_grad = jax.vmap(jax.value_and_grad(eval_circuit, argnums=0), in_axes=(0, None))
        
        def loss_function(parameters):
            "Runs one iteration of the training, computing the Loss funciton from the"
            "vectorized quantum circuit and its derivatives"
    
            f_raw, df_dphi_vals = batch_val_and_grad(phi, parameters)
            f_vals = u_0 - f_raw[0] + f_raw # Adding initial condditions: f(x) = f_b + <f(x)>
            df_dx_vals = jnp.sum(df_dphi_vals * dphi_dx, axis=1)
    
            return loss_calculation(x_values, f_vals, df_dx_vals, problem), f_vals
    
        def train_step(parameters, opt_state):
            "updates the set of parameters form an input state for one step of the training"
            "using a certain optimizer"
    
            (loss, f_vals), grad = jax.value_and_grad(loss_function, has_aux=True)(parameters) # Computes gradient of Loss over all parameters
            updates, opt_state = optimizer.update(grad, opt_state) # Computes step change of the parameters (Delta theta)
            new_parameters = optax.apply_updates(parameters, updates) # Apply Delta theta to old parameters to get new ones
    
            return new_parameters, opt_state, loss, compute_L_q(f_vals, u_exact)

    jitted_step = jax.jit(train_step) # JIT compiling
    
    loss_history = []
    lq_history = []

    for step in range(train_cfg.steps):
        if (step + 1) % 50 == 0: print(f"Training step: {step + 1}/{train_cfg.steps}")
        parameters, opt_state, loss, l_q = jitted_step(parameters, opt_state)
        loss_history.append(float(loss))
        lq_history.append(float(l_q))

    return parameters, loss_history, lq_history