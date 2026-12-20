"""Notebook entry points. No experiment runs at import time."""

from .circuits.circuit import QuantumModel
from .config import ExperimentConfig
from .problems.odes import make_problem
from .solver.trainer import Trainer


def make_trainer(config):
    if isinstance(config, dict):
        config = ExperimentConfig.from_dict(config)
    model = QuantumModel(config.circuit)
    return Trainer(model, make_problem(config.equation, config.domain), config)


def run_experiment(config):
    return make_trainer(config).train()


# Fabian | multi-seed workflow from TestingFabian/experiments/run_A1.ipynb
def run_seeds(config, seeds):
    trainer = make_trainer(config)
    return {seed: trainer.train(seed=seed) for seed in seeds}
