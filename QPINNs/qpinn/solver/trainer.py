"""Optax training loop for the quantum model."""

from dataclasses import dataclass, replace
from functools import cached_property
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..config import ExperimentConfig
from ..evaluation import evaluate, predict
from ..problems.odes import ODEProblem
from .loss import compute_L_q, total_loss


@dataclass
class TrainingResult:
    config: ExperimentConfig
    problem: ODEProblem
    model: object
    final_params: object
    loss_history: np.ndarray
    lq_history: np.ndarray
    training_seconds: float

    def predict(self, x):
        return predict(self.model, self.final_params, x, self.problem.u_0, self.config.training)

    @cached_property
    def evaluation(self):
        return evaluate(self)

    @property
    def metrics(self):
        return self.evaluation.metrics


# Fabian | Trainer structure, TestingFabian/solver/trainer.py
# Iago | prepared batches, Optax updates and quality loss, TestingIago/solver.py
class Trainer:
    """Bind one model, ODE and grid. Reuse the compiled step across seeds."""

    def __init__(self, model, problem, config):
        self.model = model
        self.problem = problem
        self.config = config
        train_cfg = config.training
        self.optimizer = optax.adam(train_cfg.learning_rate)
        self.x = jnp.asarray(problem.x_values, dtype=jnp.float64)

        # Explicit anchor independent of the order or spacing of training points.
        inputs = jnp.concatenate((jnp.zeros(1), self.x))
        self.batch = model.prepare_batch(inputs, train_cfg.diff_mode)
        self.u_exact = problem.analytical_sol(self.x) if problem.analytical_sol else None
        self._step = jax.jit(self.train_step)
        self._metrics = jax.jit(self._loss_and_quality)

    def compute_loss(self, parameters):
        """Return the scalar physics loss and trial solution at training points."""
        f_raw, df_dx = self.batch(parameters)
        return total_loss(f_raw, df_dx, self.x, self.problem, self.config.training)

    def _loss_and_quality(self, parameters):
        loss, f_vals = self.compute_loss(parameters)
        return loss, compute_L_q(f_vals, self.u_exact)

    def train_step(self, parameters, opt_state):
        (loss, l_q), grad = jax.value_and_grad(self._loss_and_quality, has_aux=True)(parameters)
        updates, opt_state = self.optimizer.update(grad, opt_state, parameters)
        new_parameters = optax.apply_updates(parameters, updates)
        return new_parameters, opt_state, loss, l_q

    def train(self, seed=None):
        """Initialise new weights and Adam state, retaining the compiled step."""
        train_cfg = self.config.training
        if seed is not None:
            train_cfg = replace(train_cfg, seed=seed)
        parameters = self.model.initialize_parameters(train_cfg.seed)
        opt_state = self.optimizer.init(parameters)
        loss_history, lq_history = [], []

        start = perf_counter()
        for _ in range(train_cfg.steps):
            parameters, opt_state, loss, l_q = self._step(parameters, opt_state)
            loss_history.append(loss)
            lq_history.append(l_q)

        # Record both metrics at the same parameter values, including the final update.
        loss, l_q = self._metrics(parameters)
        loss_history.append(loss)
        lq_history.append(l_q)
        loss_history, lq_history = np.asarray(loss_history), np.asarray(lq_history)
        elapsed = perf_counter() - start
        if not np.all(np.isfinite(loss_history)):
            raise FloatingPointError("Non-finite loss. Check the grid and learning rate.")
        return TrainingResult(replace(self.config, training=train_cfg), self.problem, self.model,
                              parameters, loss_history, lq_history, elapsed)
