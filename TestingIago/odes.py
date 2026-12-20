from dataclasses import dataclass
from typing import Callable, Optional
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

@dataclass(frozen=True)
class ODEProblem: # Basic structure of any ODE problem
    name: str
    residual_fn: Callable # Differential equaiton in the residual form F(df/dx, f(x), x) = 0
    u_0: float
    x_values: jnp.ndarray
    analytical_sol: Optional[Callable] = None # Analytical solution of the ODE if possible

def make_singular_tan_ode(lamb, k, u_0, x_values):
    def residual(x, f_x, dfdx):
        return dfdx + lamb * f_x * (k + jnp.tan(lamb * x))

    def analytical_sol(x):
        return u_0 * jnp.exp(-k * lamb * x) * jnp.cos(lamb * x)

    return ODEProblem(
        name=f"singluar_tan_ode_lam{lamb}_k{k}",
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
        name=f"example_ode_lam{lamb}_k{k}",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=analytical_sol,
    )

def make_non_trivial_dyn_ode(u_0, x_values):
    def residual(x, u, dudx):
        return dudx - 4.0*u + 6.0*u**2 - jnp.sin(50.0 * x) - u * jnp.cos(25.0 * x) + 0.5

    x_min, x_max = float(jnp.min(x_values)), float(jnp.max(x_values))
    sol = solve_ivp(
        lambda x, u: 4.0 * u - 6.0 * u**2 + np.sin(50.0 * x) + u * np.cos(25.0 * x) - 0.5,
        (x_min, x_max),
        [u_0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )

    def reference_sol(x):
        return jnp.asarray(sol.sol(np.asarray(x))[0])

    return ODEProblem(
        name="non_trivial_ode",
        residual_fn=residual,
        u_0=u_0,
        x_values=x_values,
        analytical_sol=reference_sol,
    )