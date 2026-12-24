"""Circuit, ODE and training settings."""

from dataclasses import dataclass
from math import isfinite


# Iago | TestingIago/experiments.py
@dataclass(frozen=True)
class CircuitConfig:
    num_qubits: int = 6
    d_layers: int = 5
    ansatz: str = "hea"
    depth_b: int = 1
    N_b: int = 3
    feature_map: str = "ChebT"
    evolution: str | None = None
    evolution_time: float = 2.0
    evolution_seed: int = 0

    def __post_init__(self):
        if self.ansatz not in {"hea", "aba"}:
            raise ValueError("Choose hea or aba")
        if min(self.num_qubits, self.d_layers, self.depth_b, self.N_b) < 1:
            raise ValueError("Qubit counts, depths and block widths must be positive")
        if self.ansatz == "hea" and self.depth_b != 1:
            raise ValueError("HEA uses d_layers for depth. Set depth_b=1")
        if self.evolution not in {None, "ising", "heisenberg"}:
            raise ValueError("Choose None, 'ising', or 'heisenberg' for evolution")
        if self.evolution is not None and (not isfinite(self.evolution_time) or self.evolution_time < 0):
            raise ValueError("Evolution time must be finite and >= 0 when enabled")


# Iago + Fabian | one selector distinguishes input PSR from full PSR
@dataclass(frozen=True)
class TrainConfig:
    steps: int = 250
    learning_rate: float = 0.025
    seed: int = 42
    diff_mode: str = "autodiff"
    boundary_mode: str = "floating"
    weight: float = 1.0
    init_dtype: str = "float64"

    def __post_init__(self):
        if self.diff_mode not in {"autodiff", "param_shift", "full_psr"}:
            raise ValueError("Choose autodiff, param_shift or full_psr")
        if self.boundary_mode not in {"floating", "pinned"}:
            raise ValueError("Choose floating or pinned")
        if self.steps < 1 or not isfinite(self.learning_rate) or self.learning_rate < 0:
            raise ValueError("Expected positive steps and a non-negative learning rate")
        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError("Invalid boundary weight")


@dataclass(frozen=True)
class DomainConfig:
    x_min: float = 0.0
    x_max: float = 0.9
    num_points: int = 20
    grid_type: str = "uniform"

    def __post_init__(self):
        if not 0 <= self.x_min < self.x_max < 1:
            raise ValueError("Expected 0 <= x_min < x_max < 1")
        if self.num_points < 2:
            raise ValueError("The training grid needs at least two points")
        if self.grid_type not in {"uniform", "chebyshev", "right_clustered"}:
            raise ValueError("Choose 'uniform', 'chebyshev', or 'right_clustered'")


@dataclass(frozen=True)
class EquationConfig:
    name: str = "tan"
    lamb: float = 1.5
    kappa: float = 0.1
    u_0: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    circuit: CircuitConfig = CircuitConfig()
    equation: EquationConfig = EquationConfig()
    training: TrainConfig = TrainConfig()
    domain: DomainConfig = DomainConfig()

    @classmethod
    def from_dict(cls, config):
        """Convert Diego-style nested dictionaries once, outside JAX."""
        data = dict(config)
        for name, kind in (("circuit", CircuitConfig), ("equation", EquationConfig),
                           ("training", TrainConfig), ("domain", DomainConfig)):
            if name in data and not isinstance(data[name], kind):
                values = dict(data[name])
                if name == "training" and "use_psr" in values:
                    if "diff_mode" in values:
                        raise ValueError("Specify diff_mode or use_psr, not both")
                    values["diff_mode"] = "full_psr" if values.pop("use_psr") else "autodiff"
                data[name] = kind(**values)
        return cls(**data)
