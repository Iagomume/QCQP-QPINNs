"""Physics loss and reference error."""

import jax.numpy as jnp

from .boundary import apply_boundary


# Iago | TestingIago/solver.py
def compute_L_q(f_x, u_exact):
    """Reference error, kept out of the optimisation objective."""
    return jnp.mean((f_x - u_exact) ** 2) if u_exact is not None else jnp.nan


def MSE_loss_type(a, b):
    return (a - b)**2


def loss_calculation(x, f_x, dfdx, problem):
    F = problem.residual_fn(x, f_x, dfdx)
    return jnp.mean(MSE_loss_type(F, 0))


# Fabian + Iago | boundary loss and generic ODE residual
def total_loss(f_raw, df_dx, x, problem, train_cfg):
    # The solver prepends an explicit boundary point to the model inputs.
    # Only the original collocation points contribute to the residual.
    f_x, bnd_loss = apply_boundary(f_raw[1:], f_raw[0], problem.u_0,
                                   train_cfg.boundary_mode, train_cfg.weight)
    res_loss = loss_calculation(x, f_x, df_dx[1:], problem)
    return res_loss + bnd_loss, f_x
