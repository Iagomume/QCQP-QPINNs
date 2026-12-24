"""Optax training loop for the quantum model."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..circuits.circuit import DQC
from ..config import ExperimentConfig
from ..problems.odes import ODEProblem, make_problem
from .boundary import apply_boundary
from .loss import compute_L_q, total_loss


@dataclass
class TrainingResult:
    config: ExperimentConfig
    problem: ODEProblem
    model: DQC
    final_params: object
    loss_history: np.ndarray
    lq_history: np.ndarray

    # Fabian and Iago | evaluate the trained solution with the same boundary as in training.
    def evaluate_solution(self, x):
        x = jnp.asarray(x, dtype=jnp.float64)
        inputs = jnp.concatenate((jnp.zeros(1), x.ravel()))
        values = jax.vmap(self.model.evaluate, in_axes=(None, 0))(self.final_params, inputs)
        f_x, _ = apply_boundary(values[1:], values[0], self.problem.u_0, self.config.training.boundary_mode)
        return f_x.reshape(x.shape)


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

    def loss_function(self, parameters):
        """Return the scalar physics loss and trial solution at training points."""
        f_raw, df_dx = self.batch(parameters)
        return total_loss(f_raw, df_dx, self.x, self.problem, self.config.training)

    def _loss_and_quality(self, parameters):
        loss, f_vals = self.loss_function(parameters)
        return loss, compute_L_q(f_vals, self.u_exact)

    def train_step(self, parameters, opt_state):
        (loss, l_q), grad = jax.value_and_grad(self._loss_and_quality, has_aux=True)(parameters)
        updates, opt_state = self.optimizer.update(grad, opt_state, parameters)
        new_parameters = optax.apply_updates(parameters, updates)
        return new_parameters, opt_state, loss, l_q

    def train(self, seed=None, initial_params=None):
        """Initialise new weights and Adam state, retaining the compiled step."""
        train_cfg = self.config.training
        if seed is not None:
            train_cfg = replace(train_cfg, seed=seed)
        if initial_params is None:
            parameters = self.model.initialize_parameters(train_cfg.seed, train_cfg.init_dtype)
        else:
            parameters = jnp.asarray(initial_params, dtype=jnp.float64)
        opt_state = self.optimizer.init(parameters)
        loss_history, lq_history = [], []

        for _ in range(train_cfg.steps):
            parameters, opt_state, loss, l_q = self._step(parameters, opt_state)
            loss_history.append(loss)
            lq_history.append(l_q)

        # Record both metrics at the same parameter values, including the final update.
        loss, l_q = self._metrics(parameters)
        loss_history.append(loss)
        lq_history.append(l_q)
        loss_history, lq_history = np.asarray(loss_history), np.asarray(lq_history)
        if not np.all(np.isfinite(loss_history)):
            raise FloatingPointError("Non-finite loss. Check the grid and learning rate.")
        return TrainingResult(replace(self.config, training=train_cfg), self.problem, self.model,
                              parameters, loss_history, lq_history)

def make_trainer(config):
    if isinstance(config, dict):
        config = ExperimentConfig.from_dict(config)
    model = DQC(config.circuit)
    return Trainer(model, make_problem(config.equation, config.domain), config)

def run_experiment(config, initial_params=None):
    return make_trainer(config).train(initial_params=initial_params)