"""Run from QPINNs/ with python -m unittest discover -s tests."""

import unittest

import jax
import numpy as np

from qpinn import CircuitConfig, QuantumModel, make_trainer, run_experiment


class MergeChecks(unittest.TestCase):
    def test_input_derivative(self):
        # Fabian's explicit shifts vs JAX on Iago's circuit.
        for fm in ("Prod", "Cheb", "ChebT"):
            config = CircuitConfig(num_qubits=3, d_layers=2, ansatz="aba", N_b=2, feature_map=fm)
            model = QuantumModel(config)
            theta = model.initialize_parameters(42)
            _, df_dx = model.value_and_derivative(theta, 0.37, "param_shift")
            expected = jax.grad(model.evaluate, argnums=1)(theta, 0.37)
            np.testing.assert_allclose(df_dx, expected, atol=1e-10)

    def test_loss_gradient(self):
        # Check that the full PSR includes the gradient of the floating boundary.
        gradients = []
        for mode in ("autodiff", "full_psr"):
            trainer = make_trainer({
                "circuit": {"num_qubits": 2, "d_layers": 1},
                "training": {"diff_mode": mode},
                "domain": {"num_points": 4},
            })
            theta = trainer.model.initialize_parameters(42)
            gradient = jax.jit(jax.grad(trainer.compute_loss, has_aux=True))
            gradients.append(gradient(theta)[0])
        np.testing.assert_allclose(*gradients, atol=1e-9)

    def test_original_runs(self):
        # Reference losses before update 5 from Fabian and Iago at 4a7891b (x64).
        for name, expected in [("weighted_tan", 61.06422488), ("inhomogeneous", 46.80300570)]:
            result = run_experiment({
                "circuit": {"num_qubits": 4, "d_layers": 3, "feature_map": "ChebT"},
                "equation": {"name": name, "lamb": 8.0, "kappa": 0.1, "u_0": 1.0},
                "domain": {"num_points": 10},
                "training": {"steps": 5, "learning_rate": 0.01, "seed": 42},
            })
            self.assertAlmostEqual(float(result.predict(0.0)), 1.0)
            np.testing.assert_allclose(result.loss_history[4], expected, rtol=1e-7)
