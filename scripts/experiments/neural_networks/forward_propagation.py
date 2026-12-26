import time

import numpy as np

from scripts.project_paths import NORMALIZED_DIR

from scripts.experiments.neural_networks.dense_layer import (
    DenseLayer,
)

from scripts.experiments.neural_networks.activation_functions import (
    relu,
)


# ==========================================
# Feedforward neural network
# ==========================================

class NeuralNetwork:

    def __init__(self, layers):

        self.layers = list(layers)

        if not self.layers:
            raise ValueError("Network must contain layers")

        for previous, current in zip(
            self.layers[:-1],
            self.layers[1:]
        ):
            if previous.output_size != current.input_size:
                raise ValueError(
                    "Incompatible layer dimensions"
                )

    @property
    def num_parameters(self):
        return sum(
            layer.num_parameters
            for layer in self.layers
        )

    @property
    def parameter_memory(self):
        return sum(
            layer.parameter_memory
            for layer in self.layers
        )

    @property
    def macs_per_sample(self):
        return sum(
            layer.macs_per_sample
            for layer in self.layers
        )

    def forward(self, inputs, return_intermediates=False):

        output = np.asarray(
            inputs,
            dtype=np.float32
        )

        intermediates = []

        for layer in self.layers:

            output = layer.forward(output)

            if return_intermediates:
                intermediates.append(output)

        if return_intermediates:
            return output, intermediates

        return output

    def predict(self, inputs):

        logits = self.forward(inputs)

        return np.argmax(logits, axis=-1)


# ==========================================
# Small demonstration network
# ==========================================

def create_demo_network():

    weights1 = np.array(
        [
            [0.6, -0.3, 0.8, 0.1],
            [-0.4, 0.7, -0.2, 0.5],
            [0.3, 0.2, -0.6, 0.9]
        ],
        dtype=np.float32
    )

    biases1 = np.array(
        [-0.2, 0.1, 0.0, -0.1],
        dtype=np.float32
    )

    weights2 = np.array(
        [
            [0.5, -0.3, 0.2],
            [-0.4, 0.6, 0.1],
            [0.7, 0.2, -0.5],
            [0.1, -0.2, 0.8]
        ],
        dtype=np.float32
    )

    biases2 = np.array(
        [0.1, -0.1, 0.0],
        dtype=np.float32
    )

    hidden_layer = DenseLayer(
        weights1,
        biases1,
        activation=relu
    )

    output_layer = DenseLayer(
        weights2,
        biases2,
        activation=None
    )

    return NeuralNetwork(
        [hidden_layer, output_layer]
    )


# ==========================================
# Single-sample verification
# ==========================================

def single_sample_experiment(network):

    x = np.array(
        [1.2, -0.5, 0.8],
        dtype=np.float32
    )

    logits, intermediates = network.forward(
        x,
        return_intermediates=True
    )

    hidden = intermediates[0]

    predicted_class = network.predict(x)

    print("\n--- Single-Sample Forward Propagation ---")

    print("Input:", x)
    print("Hidden layer:", hidden)
    print("Output logits:", logits)
    print("Predicted class:", predicted_class)

    np.testing.assert_allclose(
        hidden,
        [0.96, 0.0, 0.58, 0.49],
        atol=1e-6
    )

    np.testing.assert_allclose(
        logits,
        [1.035, -0.370, 0.294],
        atol=1e-6
    )

    assert predicted_class == 0

    print("Single-sample verification passed!")


# ==========================================
# Batch verification
# ==========================================

def batch_experiment(network):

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

    batch_output = network.forward(x)

    reference = np.stack(
        [network.forward(sample) for sample in x]
    )

    difference = np.max(
        np.abs(batch_output - reference)
    )

    np.testing.assert_allclose(
        batch_output,
        reference,
        atol=1e-6
    )

    print("\n--- Batch Forward Propagation ---")

    print("Input shape:", x.shape)
    print("Output shape:", batch_output.shape)

    print("\nOutput logits:")
    print(batch_output)

    print("\nPredicted classes:", network.predict(x))

    print("Maximum reference difference:", difference)

    print("Batch verification passed!")


# ==========================================
# Network resource analysis
# ==========================================

def print_resources(network):

    print("\n--- Network Resource Requirements ---")

    print(
        f"{'Layer':<12}"
        f"{'Inputs':>10}"
        f"{'Outputs':>10}"
        f"{'Params':>12}"
        f"{'MACs':>12}"
        f"{'Bytes':>12}"
    )

    print("-" * 68)

    for i, layer in enumerate(network.layers):

        print(
            f"{'Layer ' + str(i + 1):<12}"
            f"{layer.input_size:10d}"
            f"{layer.output_size:10d}"
            f"{layer.num_parameters:12d}"
            f"{layer.macs_per_sample:12d}"
            f"{layer.parameter_memory:12d}"
        )

    print("-" * 68)

    print("Total parameters:", network.num_parameters)
    print("Total MACs:", network.macs_per_sample)
    print("Parameter memory:", network.parameter_memory, "bytes")

    print(
        "Parameter memory (KiB):",
        network.parameter_memory / 1024
    )


# ==========================================
# MFCC-sized neural network
# ==========================================

def create_mfcc_network():

    rng = np.random.default_rng(42)

    dimensions = [637, 32, 16, 3]

    layers = []

    for i in range(len(dimensions) - 1):

        input_size = dimensions[i]
        output_size = dimensions[i + 1]

        weights = rng.normal(
            0.0,
            np.sqrt(2.0 / input_size),
            size=(input_size, output_size)
        ).astype(np.float32)

        biases = np.zeros(
            output_size,
            dtype=np.float32
        )

        is_output = i == len(dimensions) - 2

        layer = DenseLayer(
            weights,
            biases,
            activation=None if is_output else relu
        )

        layers.append(layer)

    return NeuralNetwork(layers)


# ==========================================
# Real MFCC input experiment
# ==========================================

def mfcc_experiment():

    print("\n--- Real MFCC Input Experiment ---")

    dataset_path = NORMALIZED_DIR / "train.npz"

    with np.load(dataset_path, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]

    if X.shape[1:] != (49, 13, 1):
        raise ValueError("Unexpected MFCC input shape")

    class_names = {
        0: "yes",
        1: "unknown",
        2: "background"
    }

    network = create_mfcc_network()

    # Select one recording from each class
    indices = [
        np.flatnonzero(y == class_id)[0]
        for class_id in range(3)
    ]

    samples = X[indices]

    labels = y[indices]

    flattened = samples.reshape(
        samples.shape[0],
        -1
    )

    logits, intermediates = network.forward(
        flattened,
        return_intermediates=True
    )

    predictions = network.predict(flattened)

    print("Original input shape:", samples.shape)
    print("Flattened input shape:", flattened.shape)

    for i, output in enumerate(intermediates):

        print(
            f"Layer {i + 1} output shape:",
            output.shape
        )

    print("\n--- Sample Predictions ---")

    for i in range(len(labels)):

        print("\nSample:", i + 1)

        print(
            "Actual class:",
            class_names[int(labels[i])]
        )

        print("Logits:", logits[i])

        print(
            "Predicted class:",
            class_names[int(predictions[i])]
        )

    assert logits.shape == (3, 3)
    assert np.all(np.isfinite(logits))

    print("\nAll logits finite: True")

    print_resources(network)

    return network, X


# ==========================================
# Inference performance benchmark
# ==========================================

def benchmark(network, X):

    print("\n--- Forward Propagation Benchmark ---")

    runs = 1000

    for batch_size in (1, 32):

        inputs = X[:batch_size].reshape(
            batch_size,
            -1
        )

        for _ in range(20):
            network.forward(inputs)

        timings = []

        for _ in range(runs):

            start = time.perf_counter_ns()

            network.forward(inputs)

            end = time.perf_counter_ns()

            timings.append(end - start)

        median = np.median(timings)
        p95 = np.percentile(timings, 95)

        print("\nBatch size:", batch_size)
        print("Benchmark runs:", runs)

        print(
            f"Median latency: "
            f"{median / 1000:.3f} us"
        )

        print(
            f"P95 latency: "
            f"{p95 / 1000:.3f} us"
        )

        print(
            f"Amortized time per sample: "
            f"{median / batch_size / 1000:.3f} us"
        )

        print(
            "MACs per batch:",
            batch_size * network.macs_per_sample
        )

        print(
            f"Throughput: "
            f"{batch_size * 1e9 / median:.2f} samples/s"
        )


def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Forward Propagation Experiment")
    print("==============================")

    demo_network = create_demo_network()

    single_sample_experiment(demo_network)

    batch_experiment(demo_network)

    print_resources(demo_network)

    mfcc_network, X = mfcc_experiment()

    benchmark(mfcc_network, X)

    print("\nAll forward propagation tests passed!")


if __name__ == "__main__":
    main()