import time

import numpy as np

from scripts.experiments.neural_networks.artificial_neuron import (
    weighted_sum,
)

from scripts.experiments.neural_networks.activation_functions import (
    relu,
)


# ==========================================
# Dense layer implementation
# ==========================================

class DenseLayer:

    def __init__(self, weights, biases, activation=None):

        self.weights = np.asarray(
            weights,
            dtype=np.float32
        )

        self.biases = np.asarray(
            biases,
            dtype=np.float32
        )

        if self.weights.ndim != 2:
            raise ValueError("Weights must be a 2D matrix")

        self.input_size, self.output_size = (
            self.weights.shape
        )

        if self.biases.shape != (self.output_size,):
            raise ValueError("Invalid bias shape")

        self.activation = activation

    @property
    def num_parameters(self):
        return self.weights.size + self.biases.size

    @property
    def parameter_memory(self):
        return self.weights.nbytes + self.biases.nbytes

    @property
    def macs_per_sample(self):
        return self.input_size * self.output_size

    def forward(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.ndim not in (1, 2):
            raise ValueError(
                "Inputs must be a vector or batch matrix"
            )

        if inputs.shape[-1] != self.input_size:
            raise ValueError("Invalid input shape")

        z = inputs @ self.weights + self.biases

        if self.activation is None:
            return z

        return self.activation(z)


# ==========================================
# Reference implementation
# ==========================================

def reference_forward(inputs, weights, biases):

    inputs = np.asarray(
        inputs,
        dtype=np.float32
    )

    single_sample = inputs.ndim == 1

    inputs = np.atleast_2d(inputs)

    outputs = np.empty(
        (inputs.shape[0], weights.shape[1]),
        dtype=np.float32
    )

    for i, sample in enumerate(inputs):

        for j in range(weights.shape[1]):

            z = weighted_sum(
                sample,
                weights[:, j],
                biases[j]
            )

            outputs[i, j] = relu(z)

    if single_sample:
        return outputs[0]

    return outputs


# ==========================================
# Single-sample experiment
# ==========================================

def single_sample_experiment():

    x = np.array(
        [1.2, -0.5, 0.8],
        dtype=np.float32
    )

    weights = np.array(
        [
            [0.6, -0.3, 0.8, 0.1],
            [-0.4, 0.7, -0.2, 0.5],
            [0.3, 0.2, -0.6, 0.9]
        ],
        dtype=np.float32
    )

    biases = np.array(
        [-0.2, 0.1, 0.0, -0.1],
        dtype=np.float32
    )

    layer = DenseLayer(
        weights,
        biases,
        activation=relu
    )

    z = x @ weights + biases

    output = layer.forward(x)

    reference = reference_forward(
        x,
        weights,
        biases
    )

    print("\n--- Single-Sample Experiment ---")

    print("Input:", x)
    print("Input shape:", x.shape)

    print("\nWeight matrix:")
    print(weights)

    print("\nWeight shape:", weights.shape)
    print("Bias vector:", biases)

    print("\nPre-activation:", z)
    print("ReLU output:", output)
    print("Output shape:", output.shape)

    print("\nReference output:", reference)

    difference = np.max(
        np.abs(output - reference)
    )

    print("Maximum reference difference:", difference)

    np.testing.assert_allclose(
        output,
        reference,
        atol=1e-6
    )

    np.testing.assert_allclose(
        output,
        [0.96, 0.0, 0.58, 0.49],
        atol=1e-6
    )

    print("\n--- Resource Requirements ---")

    print("Input size:", layer.input_size)
    print("Output size:", layer.output_size)
    print("Number of weights:", weights.size)
    print("Number of biases:", biases.size)
    print("Total parameters:", layer.num_parameters)
    print("MACs per sample:", layer.macs_per_sample)
    print("Parameter memory:", layer.parameter_memory, "bytes")

    return layer


# ==========================================
# Batch processing experiment
# ==========================================

def batch_experiment(layer):

    x = np.array(
        [
            [1.2, -0.5, 0.8],
            [0.5, 0.2, -0.1],
            [-1.0, 0.8, 0.4],
            [0.0, 0.0, 0.0],
            [2.0, -1.0, 1.0]
        ],
        dtype=np.float32
    )

    output = layer.forward(x)

    reference = reference_forward(
        x,
        layer.weights,
        layer.biases
    )

    print("\n--- Batch Processing Experiment ---")

    print("Input batch shape:", x.shape)
    print("Output batch shape:", output.shape)

    print("\nInput batch:")
    print(x)

    print("\nOutput batch:")
    print(output)

    difference = np.max(
        np.abs(output - reference)
    )

    print("\nMaximum reference difference:", difference)

    np.testing.assert_allclose(
        output,
        reference,
        atol=1e-6
    )

    print(
        "Total batch MACs:",
        x.shape[0] * layer.macs_per_sample
    )

    print("Batch verification passed!")


# ==========================================
# MFCC-sized dense layer benchmark
# ==========================================

def benchmark_dense_layer():

    rng = np.random.default_rng(42)

    input_size = 637
    output_size = 32
    batch_size = 32

    weights = rng.normal(
        0.0,
        0.05,
        size=(input_size, output_size)
    ).astype(np.float32)

    biases = np.zeros(
        output_size,
        dtype=np.float32
    )

    inputs = rng.normal(
        0.0,
        1.0,
        size=(batch_size, input_size)
    ).astype(np.float32)

    layer = DenseLayer(
        weights,
        biases,
        activation=relu
    )

    reference = reference_forward(
        inputs,
        weights,
        biases
    )

    optimized = layer.forward(inputs)

    difference = np.max(
        np.abs(reference - optimized)
    )

    np.testing.assert_allclose(
        reference,
        optimized,
        atol=1e-5,
        rtol=1e-5
    )

    print("\n--- MFCC-Sized Dense Layer ---")

    print("Input size:", input_size)
    print("Output size:", output_size)
    print("Batch size:", batch_size)

    print("Parameters:", layer.num_parameters)
    print("MACs per sample:", layer.macs_per_sample)

    print(
        "MACs per batch:",
        batch_size * layer.macs_per_sample
    )

    print(
        "Parameter memory:",
        layer.parameter_memory,
        "bytes"
    )

    print(
        "Parameter memory (KiB):",
        layer.parameter_memory / 1024
    )

    print("Maximum reference difference:", difference)

    # Warm-up
    for _ in range(5):

        reference_forward(
            inputs,
            weights,
            biases
        )

        layer.forward(inputs)

    runs = 100

    reference_times = []
    optimized_times = []

    for _ in range(runs):

        start = time.perf_counter_ns()

        reference_forward(
            inputs,
            weights,
            biases
        )

        end = time.perf_counter_ns()

        reference_times.append(end - start)

        start = time.perf_counter_ns()

        layer.forward(inputs)

        end = time.perf_counter_ns()

        optimized_times.append(end - start)

    ref_median = np.median(reference_times)
    opt_median = np.median(optimized_times)

    print("\n--- Performance Benchmark ---")

    print("Benchmark runs:", runs)

    print(
        f"Reference median: "
        f"{ref_median / 1e6:.4f} ms"
    )

    print(
        f"Optimized median: "
        f"{opt_median / 1e6:.4f} ms"
    )

    print(
        f"Optimized P95: "
        f"{np.percentile(optimized_times, 95) / 1e6:.4f} ms"
    )

    print(
        f"Speedup: "
        f"{ref_median / opt_median:.2f}x"
    )


def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Dense Layer Experiment")
    print("======================")

    layer = single_sample_experiment()

    batch_experiment(layer)

    benchmark_dense_layer()

    print("\nAll dense layer tests passed!")


if __name__ == "__main__":
    main()