"""Shared QPINN solver. Import once to configure TensorCircuit and JAX."""

import jax
import tensorcircuit as tc

# Iago | TestingIago/quantum_circuit.py
jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")

from .circuits.circuit import QuantumModel
from .config import CircuitConfig, DomainConfig, EquationConfig, ExperimentConfig, TrainConfig
from .evaluation import evaluate, save_result
from .experiments import make_trainer, run_experiment, run_seeds
from .plotting import plot_extrapolation, plot_loss, plot_solution
from .problems.odes import ODEProblem
from .solver.trainer import Trainer, TrainingResult

__all__ = [
    "CircuitConfig", "DomainConfig", "EquationConfig", "ExperimentConfig", "TrainConfig",
    "ODEProblem", "QuantumModel", "Trainer",
    "plot_solution", "plot_loss", "plot_extrapolation",
    "TrainingResult", "run_experiment", "run_seeds", "make_trainer", "evaluate", "save_result",
]
