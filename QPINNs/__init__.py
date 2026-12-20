"""Shared QPINN solver. Import once to configure TensorCircuit and JAX."""

import jax
import tensorcircuit as tc

# Iago | TestingIago/quantum_circuit.py
jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")

from .circuits.circuit import DQC
from .config import CircuitConfig, DomainConfig, EquationConfig, ExperimentConfig, TrainConfig
from .plotting import plot_loss, plot_solution
from .problems.odes import ODEProblem
from .solver.trainer import Trainer, TrainingResult, make_trainer, run_experiment

__all__ = [
    "CircuitConfig", "DomainConfig", "EquationConfig", "ExperimentConfig", "TrainConfig",
    "ODEProblem", "DQC", "Trainer",
    "plot_solution", "plot_loss",
    "TrainingResult", "run_experiment", "make_trainer",
]
