import time

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# Activation functions
# ==========================================

def linear(x):
    return x


def sigmoid(x):
    # Numerically stable sigmoid
    e = np.exp(-np.abs(x))

    return np.where(
        x >= 0,
        1.0 / (1.0 + e),
        e / (1.0 + e)
    )


def tanh(x):
    return np.tanh(x)


def relu(x):
    return np.maximum(0.0, x)


def leaky_relu(x, alpha=0.01):
    return np.maximum(alpha * x, x)


def relu6(x):
    return np.clip(x, 0.0, 6.0)


ACTIVATIONS = {
    "Linear": linear,
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "Leaky ReLU": leaky_relu,
    "ReLU6": relu6,
}


# ==========================================
# Numerical verification
# ==========================================

def verify_activations():
    x = np.array(
        [-10.0, -2.0, 0.0, 2.0, 10.0],
        dtype=np.float32
    )

    np.testing.assert_allclose(
        linear(x),
        x
    )

    np.testing.assert_allclose(
        sigmoid(x),
        [0.000045398, 0.1192029, 0.5,
         0.8807971, 0.9999546],
        atol=1e-6
    )

    np.testing.assert_allclose(
        tanh(x),
        [-1.0, -0.9640276, 0.0,
         0.9640276, 1.0],
        atol=1e-6
    )

    np.testing.assert_allclose(
        relu(x),
        [0.0, 0.0, 0.0, 2.0, 10.0]
    )

    np.testing.assert_allclose(
        leaky_relu(x),
        [-0.1, -0.02, 0.0, 2.0, 10.0]
    )

    np.testing.assert_allclose(
        relu6(x),
        [0.0, 0.0, 0.0, 2.0, 6.0]
    )

    # Check numerical stability
    extreme = np.array(
        [-1000.0, 1000.0],
        dtype=np.float32
    )

    for name, function in ACTIVATIONS.items():
        output = function(extreme)

        assert np.all(np.isfinite(output)), (
            f"{name} produced non-finite values"
        )

    print("All activation function tests passed!")


# ==========================================
# Numerical comparison
# ==========================================

def compare_activations():
    values = np.array(
        [-5.0, -2.0, -1.0, 0.0,
         0.96, 1.0, 2.0, 5.0, 8.0],
        dtype=np.float32
    )

    print("\n--- Activation Function Comparison ---")

    print(
        f"{'Input':>8}",
        end=""
    )

    for name in ACTIVATIONS:
        print(f"{name:>13}", end="")

    print()
    print("-" * 86)

    for x in values:
        print(f"{x:8.2f}", end="")

        for function in ACTIVATIONS.values():
            output = function(
                np.array([x], dtype=np.float32)
            )[0]

            print(f"{output:13.6f}", end="")

        print()


# ==========================================
# Performance benchmark
# ==========================================

def benchmark_activations():
    rng = np.random.default_rng(42)

    x = rng.normal(
        loc=0.0,
        scale=2.0,
        size=100_000
    ).astype(np.float32)

    runs = 100

    print("\n--- Performance Benchmark ---")
    print("Input elements:", x.size)
    print("Benchmark runs:", runs)

    print(
        f"\n{'Activation':<15}"
        f"{'Median (us)':>15}"
        f"{'P95 (us)':>15}"
        f"{'ns/element':>15}"
    )

    print("-" * 60)

    for name, function in ACTIVATIONS.items():

        # Warm-up
        for _ in range(10):
            function(x)

        timings = []

        for _ in range(runs):
            start = time.perf_counter_ns()

            function(x)

            end = time.perf_counter_ns()

            timings.append(end - start)

        median = np.median(timings)
        p95 = np.percentile(timings, 95)

        print(
            f"{name:<15}"
            f"{median / 1000:15.3f}"
            f"{p95 / 1000:15.3f}"
            f"{median / x.size:15.3f}"
        )


# ==========================================
# Visualization
# ==========================================

def plot_activations():
    x = np.linspace(
        -8.0,
        8.0,
        1000,
        dtype=np.float32
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 8)
    )

    for ax, (name, function) in zip(
        axes.flat,
        ACTIVATIONS.items()
    ):
        y = function(x)

        ax.plot(x, y, linewidth=2)

        ax.axhline(
            0,
            color="black",
            linewidth=0.7
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.7
        )

        ax.scatter(
            [0.96],
            function(
                np.array([0.96], dtype=np.float32)
            ),
            color="red",
            zorder=5,
            label="Previous neuron"
        )

        ax.set_title(name)
        ax.set_xlabel("Pre-activation (z)")
        ax.set_ylabel("Activation (a)")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Neural Network Activation Functions",
        fontsize=16
    )

    fig.tight_layout()

    plt.show()


def main():
    print("Activation Functions Experiment")
    print("===============================")

    verify_activations()
    compare_activations()
    benchmark_activations()
    plot_activations()


if __name__ == "__main__":
    main()