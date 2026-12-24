"""Initial value problems. Only the residual and u(0) enter training."""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp


# Iago | TestingIago/odes.py
@dataclass(frozen=True)
class ODEProblem:
    name: str
    residual_fn: Callable
    u_0: float
    x_values: jnp.ndarray
    analytical_sol: Callable | None = None


def make_singular_tan_ode(lamb, k, u_0, x_values):
    def residual(x, f_x, dfdx):
        return dfdx + lamb * f_x * (k + jnp.tan(lamb * x))

    def analytical_sol(x):
        return u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)

    return ODEProblem(
        name=f"singular_tan_ode_lam{lamb}_k{k}",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=analytical_sol,
    )


def make_inhomogeneous_ode(lamb, k, u_0, x_values):
    def residual(x, f_x, dfdx):
        return dfdx + k * lamb * f_x + lamb * u_0 * jnp.exp(-k * lamb * x) * jnp.sin(lamb * x)

    def analytical_sol(x):
        return u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)

    return ODEProblem(
        name=f"inhomogeneous_ode_lam{lamb}_k{k}",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=analytical_sol,
    )


# Fabian | TestingFabian/solver/loss.py
def make_weighted_tan_ode(lam, kappa, boundary, x_values):
    """Cosine-weighted residual, with the square applied by the shared MSE."""
    def residual(x, f_x, df_dx):
        c = jnp.cos(lam*x)
        s = jnp.sin(lam*x)
        return c*df_dx + lam*f_x*(kappa*c + s)

    def analytical_sol(x):
        return jnp.exp(- kappa * lam * x) * jnp.cos(lam * x)*boundary

    return ODEProblem(f"weighted_tan_ode_lam{lam}_k{kappa}", residual, boundary,
                      x_values, analytical_sol)


# Iago | TestingIago/odes.py
def make_non_trivial_dyn_ode(u_0, x_values):
    def residual(x, u, dudx):
        return dudx - 4.0*u + 6.0*u**2 - jnp.sin(50.0 * x) - u * jnp.cos(25.0 * x) + 0.5

    x_max = float(jnp.max(x_values))
    sol = solve_ivp(
        lambda x, u: 4.0 * u - 6.0 * u**2 + np.sin(50.0 * x) + u * np.cos(25.0 * x) - 0.5,
        (0.0, x_max),
        [u_0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    def reference_sol(x):
        x = np.asarray(x)
        if np.any((x < 0) | (x > x_max)):
            raise ValueError("Reference requested outside the integration interval")
        return jnp.asarray(sol.sol(x)[0])

    return ODEProblem(
        name="non_trivial_ode",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=reference_sol,
    )


def make_grid(domain):
    "Build collocation points on [x_min, x_max] according to domain.grid_type"
    if domain.grid_type == "uniform":
        return jnp.linspace(domain.x_min, domain.x_max, domain.num_points)
    if domain.grid_type == "chebyshev": # Chebyshev-Gauss-Lobatto nodes
        k = np.arange(domain.num_points)
        grid = 0.5 * (domain.x_max + domain.x_min) - 0.5 * (domain.x_max - domain.x_min) * np.cos(np.pi * k / (domain.num_points - 1))
        return grid
    if domain.grid_type == "right_clustered": # Clustered tightly near the extrapolation boundary x_max
        t = np.linspace(0.0, 1.0, domain.num_points)
        grid = domain.x_min + (domain.x_max - domain.x_min) * np.sin(0.5 * np.pi * t)
        return grid
    raise ValueError(f"Unknown grid_type '{domain.grid_type}'")



def make_problem(equation, domain):
    x_values = make_grid(domain)
    if equation.name == "nonlinear":
        return make_non_trivial_dyn_ode(equation.u_0, x_values)
    factories = {
        "tan": make_singular_tan_ode,
        "weighted_tan": make_weighted_tan_ode,
        "inhomogeneous": make_inhomogeneous_ode,
    }
    if equation.name not in factories:
        raise ValueError(f"Unknown ODE {equation.name!r}")
    if equation.name == "tan" and np.any(np.abs(np.cos(equation.lamb * np.asarray(x_values))) < 1e-12):
        raise ValueError("The training grid hits a tangent pole. Change the grid or use weighted_tan.")
    return factories[equation.name](equation.lamb, equation.kappa, equation.u_0, x_values)
