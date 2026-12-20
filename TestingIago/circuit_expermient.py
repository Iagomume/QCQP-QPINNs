import numpy as np
import quantum_circuit as qcirc
import solver
import jax
import jax.numpy as jnp

if __name__ == "__main__":
    # L(dxf, f, x) = df(x)/dx + \lambda f(x)(k + tan(\lambda x))
    num_qubits = 6
    d_layers = 4
    depth_b = 1
    N_b = 3

    key = jax.random.PRNGKey(42)
    parameters = jax.random.uniform( # Creates uniform parameter distribution for 3 gates of each qubit in each depth-d
        key,
        shape=(d_layers, depth_b, num_qubits, 3),
        minval=0.0,
        maxval=2.0 * jnp.pi,
    )
    
    x_i = 0.5

    qc = qcirc.build_circuit(x_i, num_qubits, parameters, d_layers, depth_b, N_b)
    print(qc.draw())
    print(qcirc.evaluate_circuit(x_i, num_qubits, parameters, d_layers, depth_b, N_b))