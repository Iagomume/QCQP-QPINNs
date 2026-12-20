"""Held-out prediction, extrapolation and portable experiment records."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .solver.boundary import apply_boundary


def predict(model, parameters, x, u_0, train_cfg):
    """Evaluate any scalar or array of inputs with the original boundary at zero."""
    x = jnp.asarray(x, dtype=jnp.float64)
    inputs = jnp.concatenate((jnp.zeros(1), x.ravel()))
    values = jax.vmap(model.evaluate, in_axes=(None, 0))(parameters, inputs)
    f_x, _ = apply_boundary(values[1:], values[0], u_0, train_cfg.boundary_mode)
    return f_x.reshape(x.shape)


@dataclass(frozen=True)
class Evaluation:
    x: np.ndarray
    prediction: np.ndarray
    reference: np.ndarray
    metrics: dict


def evaluate(result):
    """Report RMSE on unseen points inside [x_min, T] and on (T, x_test_max]."""
    domain = result.config.domain
    x_train = np.sort(np.asarray(result.problem.x_values))
    # Sample the interiors of the training intervals, excluding every collocation point.
    midpoints = (np.arange(domain.num_eval) + 0.5) / domain.num_eval
    x_in = domain.x_min + (domain.x_max - domain.x_min) * midpoints
    x_in = x_in[~np.isclose(x_in[:, None], x_train, rtol=0, atol=1e-12).any(axis=1)]
    if not len(x_in):
        x_in = (x_train[1:] + x_train[:-1]) / 2
    x_out = np.linspace(domain.x_max, domain.x_test_max, domain.num_eval + 1)[1:]
    x = np.concatenate((x_in, x_out))
    prediction = np.asarray(result.predict(x))
    reference_fn = result.problem.analytical_sol
    if reference_fn is None:
        return Evaluation(x, prediction, np.full_like(x, np.nan), {})
    reference = np.asarray(reference_fn(x))
    error = (prediction - reference)**2
    metrics = {
        "rmse_in": float(np.sqrt(np.mean(error[:len(x_in)]))),
        "rmse_out": float(np.sqrt(np.mean(error[len(x_in):]))),
    }
    return Evaluation(x, prediction, reference, metrics)


def save_result(result, path):
    """Save arrays and the exact run configuration without pickling model objects."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = result.evaluation
    params = {f"params_{i}": np.asarray(p)
              for i, p in enumerate(jax.tree.leaves(result.final_params))}
    np.savez_compressed(path, config=json.dumps(asdict(result.config)),
                        x_train=result.problem.x_values, x=ev.x, prediction=ev.prediction,
                        reference=ev.reference, loss_history=result.loss_history,
                        lq_history=result.lq_history, training_seconds=result.training_seconds,
                        **ev.metrics, **params)
    return path
