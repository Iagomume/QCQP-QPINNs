"""Input derivatives and optional parameter-shift gradients through the circuit."""

import jax
import jax.numpy as jnp
from tensorcircuit import experimental as tce

from ..circuits.feature_maps import angle_derivative, get_feature_map


# Fabian | TestingFabian/solver/derivations.py, converted to a standalone function
def first_derivative_psr(cost_function, thetas, angles, dangles_dx):
    """Shift each input rotation independently before applying the chain rule."""
    def contribution(i):
        angles_plus = angles.at[i].add(jnp.pi/2)
        angles_minus = angles.at[i].add(-jnp.pi/2)

        F_plus = cost_function(angles_plus, thetas)
        F_minus = cost_function(angles_minus, thetas)
        dF_dtheta_i = 0.5 * (F_plus - F_minus)
        return dF_dtheta_i * dangles_dx[i]

    return jnp.sum(jax.vmap(contribution)(jnp.arange(len(angles))))


# Iago | TestingIago/solver.py, prepared once per training grid
def quantum_batch(eval_circuit, circuit_cfg, x_values, diff_mode):
    """Return parameters -> (f_raw, df_dx) for fixed physical input points."""
    num_qubits = circuit_cfg.num_qubits
    phi_fm = get_feature_map(circuit_cfg.feature_map)
    phi = jax.vmap(phi_fm, in_axes=(None, 0))(num_qubits, x_values)

    if diff_mode == "param_shift":
        # Fabian's manual input derivative, with JAX for the optimiser gradient.
        dphi_dx = jax.vmap(angle_derivative, in_axes=(None, None, 0))(
            circuit_cfg.feature_map, num_qubits, x_values
        )

        def single(angles, dangles_dx, thetas):
            return (eval_circuit(angles, thetas),
                    first_derivative_psr(eval_circuit, thetas, angles, dangles_dx))

        return lambda parameters: jax.vmap(single, in_axes=(0, 0, None))(phi, dphi_dx, parameters)

    dphi_dx = jax.vmap(jax.jacfwd(phi_fm, argnums=1), in_axes=(None, 0))(num_qubits, x_values)
    if diff_mode == "full_psr":
        return full_psr_batch(eval_circuit, phi, dphi_dx)
    if diff_mode != "autodiff":
        raise ValueError(f"Unknown differentiation mode {diff_mode}")

    batch_val_and_grad = jax.vmap(jax.value_and_grad(eval_circuit, argnums=0), in_axes=(0, None))

    def batch(parameters):
        f_raw, df_dphi_vals = batch_val_and_grad(phi, parameters)
        df_dx_vals = jnp.sum(df_dphi_vals * dphi_dx, axis=1)
        return f_raw, df_dx_vals

    return batch


# Iago | original PSR and chain-rule contractions, isolated from boundary and loss
def full_psr_batch(eval_circuit, phi, dphi_dx):
    """Differentiate f and df/dx using shifts. JAX differentiates the outer loss."""
    psr_fn = tce.parameter_shift_grad_v2(eval_circuit, argnums=0)

    def calc_df_dx(phi_i, dphi_dx_i, params):
        df_dphi_i = psr_fn(phi_i, params)
        return jnp.dot(df_dphi_i, dphi_dx_i)

    batch_f = jax.vmap(eval_circuit, in_axes=(0, None))
    batch_df_dx = jax.vmap(calc_df_dx, in_axes=(0, 0, None))

    def forward(parameters):
        f_raw = batch_f(phi, parameters)
        df_dx = batch_df_dx(phi, dphi_dx, parameters)
        return f_raw, df_dx

    def backward(parameters, gradients):
        dLoss_df, dLoss_ddfdx = gradients
        params_shape = parameters.shape

        def f_of_flat_theta(flat_params, phi_i):
            return eval_circuit(phi_i, flat_params.reshape(params_shape))

        def dfdx_of_flat_theta(flat_params, phi_i, dphi_dx_i):
            return calc_df_dx(phi_i, dphi_dx_i, flat_params.reshape(params_shape))

        psr_f_raw = tce.parameter_shift_grad_v2(f_of_flat_theta, argnums=0)
        psr_df_dx = tce.parameter_shift_grad_v2(dfdx_of_flat_theta, argnums=0)
        batch_df_dtheta = jax.vmap(psr_f_raw, in_axes=(None, 0))
        batch_ddfdx_dtheta = jax.vmap(psr_df_dx, in_axes=(None, 0, 0))

        flat_params = parameters.reshape(-1)
        df_dtheta = batch_df_dtheta(flat_params, phi)
        ddfdx_dtheta = batch_ddfdx_dtheta(flat_params, phi, dphi_dx)
        dLoss_dtheta = (
            jnp.tensordot(dLoss_df, df_dtheta, axes=(0, 0))
            + jnp.tensordot(dLoss_ddfdx, ddfdx_dtheta, axes=(0, 0))
        ).reshape(params_shape)
        return (dLoss_dtheta,)

    # The incoming gradients already include the boundary transform. This also
    # handles d(f(x) - f(0))/dtheta without a second copy of the loss function.
    batch = jax.custom_vjp(forward)
    batch.defvjp(lambda parameters: (forward(parameters), parameters), backward)
    return batch
