import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from scripts.project_paths import (
    NORMALIZED_DIR,
    RESULTS_DIR,
)


# ==========================================
# Input validation
# ==========================================

def validate_inputs(inputs, kernel):

    inputs = np.asarray(
        inputs,
        dtype=np.float32
    )

    kernel = np.asarray(
        kernel,
        dtype=np.float32
    )

    if inputs.ndim != 2 or kernel.ndim != 2:
        raise ValueError(
            "Expected two-dimensional arrays"
        )

    if kernel.size == 0:
        raise ValueError("Empty kernel")

    if (
        kernel.shape[0] > inputs.shape[0]
        or kernel.shape[1] > inputs.shape[1]
    ):
        raise ValueError(
            "Kernel larger than input"
        )

    if not np.all(np.isfinite(inputs)):
        raise ValueError("Invalid input values")

    if not np.all(np.isfinite(kernel)):
        raise ValueError("Invalid kernel values")

    return inputs, kernel


# ==========================================
# Reference convolution
# ==========================================

def convolution_reference(
    inputs,
    kernel,
    bias=0.0
):

    inputs, kernel = validate_inputs(
        inputs,
        kernel
    )

    H, W = inputs.shape
    KH, KW = kernel.shape

    OH = H - KH + 1
    OW = W - KW + 1

    output = np.zeros(
        (OH, OW),
        dtype=np.float32
    )

    for i in range(OH):

        for j in range(OW):

            accumulator = np.float32(0.0)

            for m in range(KH):

                for n in range(KW):

                    accumulator += (
                        inputs[i + m, j + n]
                        * kernel[m, n]
                    )

            output[i, j] = (
                accumulator + np.float32(bias)
            )

    return output


# ==========================================
# Vectorized convolution
# ==========================================

def convolution_vectorized(
    inputs,
    kernel,
    bias=0.0
):

    inputs, kernel = validate_inputs(
        inputs,
        kernel
    )

    windows = sliding_window_view(
        inputs,
        kernel.shape
    )

    output = np.einsum(
        "ijmn,mn->ij",
        windows,
        kernel
    )

    return output + np.float32(bias)


# ==========================================
# Numerical verification
# ==========================================

def verify_convolution():

    print("\n--- Numerical Verification ---")

    inputs = np.array([
        [1, 2, 0, 3, 1],
        [0, 1, 2, 1, 0],
        [3, 1, 0, 2, 2],
        [2, 0, 1, 3, 1],
        [1, 2, 3, 0, 2],
    ], dtype=np.float32)

    kernel = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1],
    ], dtype=np.float32)

    reference = convolution_reference(
        inputs,
        kernel
    )

    optimized = convolution_vectorized(
        inputs,
        kernel
    )

    expected = np.array([
        [ 1, -2,  0],
        [ 0,  0,  2],
        [ 2,  2,  1],
    ], dtype=np.float32)

    print("Input matrix:")
    print(inputs)

    print("\nKernel:")
    print(kernel)

    print("\nReference output:")
    print(reference)

    print("\nVectorized output:")
    print(optimized)

    np.testing.assert_allclose(
        reference,
        expected,
        atol=1e-6
    )

    np.testing.assert_allclose(
        optimized,
        reference,
        atol=1e-6
    )

    print("\nInput shape:", inputs.shape)
    print("Kernel shape:", kernel.shape)
    print("Output shape:", optimized.shape)

    print(
        "Maximum difference:",
        np.max(np.abs(reference - optimized))
    )

    print("\nNumerical verification passed!")


# ==========================================
# Additional test cases
# ==========================================

def verify_special_cases():

    print("\n--- Special Cases ---")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(10, 8)
    ).astype(np.float32)

    identity = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ], dtype=np.float32)

    output = convolution_vectorized(
        inputs,
        identity
    )

    np.testing.assert_allclose(
        output,
        inputs[1:-1, 1:-1]
    )

    print("Identity kernel: passed")

    zero_kernel = np.zeros(
        (3, 3),
        dtype=np.float32
    )

    output = convolution_vectorized(
        inputs,
        zero_kernel,
        bias=0.5
    )

    np.testing.assert_allclose(
        output,
        0.5
    )

    print("Zero kernel with bias: passed")

    ones = np.ones(
        (10, 8),
        dtype=np.float32
    )

    kernel = np.ones(
        (3, 3),
        dtype=np.float32
    )

    output = convolution_vectorized(
        ones,
        kernel
    )

    np.testing.assert_allclose(
        output,
        9.0
    )

    print("Constant input: passed")

    kernel = rng.normal(
        size=(3, 5)
    ).astype(np.float32)

    reference = convolution_reference(
        inputs,
        kernel
    )

    optimized = convolution_vectorized(
        inputs,
        kernel
    )

    np.testing.assert_allclose(
        optimized,
        reference,
        atol=1e-5,
        rtol=1e-5
    )

    print("Non-square kernel: passed")


# ==========================================
# Load real MFCC samples
# ==========================================

def load_mfcc_samples():

    with np.load(
        NORMALIZED_DIR / "train.npz",
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    rng = np.random.default_rng(42)

    samples = {}

    class_names = [
        "yes",
        "unknown",
        "background",
    ]

    for class_id, name in enumerate(class_names):

        indices = np.flatnonzero(
            y == class_id
        )

        index = rng.choice(indices)

        samples[name] = X[index, :, :, 0]

    return samples


# ==========================================
# Experimental kernels
# ==========================================

def create_kernels():

    return {
        "Temporal Difference": np.array([
            [-1, -1, -1],
            [ 0,  0,  0],
            [ 1,  1,  1],
        ], dtype=np.float32),

        "Coefficient Difference": np.array([
            [-1, 0, 1],
            [-1, 0, 1],
            [-1, 0, 1],
        ], dtype=np.float32),

        "Local Average": (
            np.ones(
                (3, 3),
                dtype=np.float32
            ) / 9.0
        ),

        "Laplacian": np.array([
            [ 0, -1,  0],
            [-1,  4, -1],
            [ 0, -1,  0],
        ], dtype=np.float32),
    }


# ==========================================
# TensorFlow reference
# ==========================================

def verify_tensorflow(inputs, kernel):

    import tensorflow as tf

    print("\n--- TensorFlow Verification ---")

    bias = np.float32(0.25)

    # NHWC: batch, height, width, channels

    tf_input = tf.convert_to_tensor(
        inputs[None, :, :, None]
    )

    # KH, KW, input channels, output channels

    tf_kernel = tf.convert_to_tensor(
        kernel[:, :, None, None]
    )

    tf_output = tf.nn.conv2d(
        tf_input,
        tf_kernel,
        strides=1,
        padding="VALID"
    )

    tf_output = (
        tf_output.numpy()[0, :, :, 0]
        + bias
    )

    numpy_output = convolution_vectorized(
        inputs,
        kernel,
        bias=bias
    )

    difference = np.max(
        np.abs(numpy_output - tf_output)
    )

    print("TensorFlow input:", tf_input.shape)
    print("TensorFlow kernel:", tf_kernel.shape)
    print("Output shape:", tf_output.shape)
    print("Maximum difference:", difference)

    np.testing.assert_allclose(
        numpy_output,
        tf_output,
        atol=1e-5,
        rtol=1e-5
    )

    print("TensorFlow verification passed!")


# ==========================================
# Real MFCC convolution
# ==========================================

def mfcc_experiment(samples, kernels):

    print("\n--- Real MFCC Convolution ---")

    outputs = {}

    for name, inputs in samples.items():

        print(f"\nClass: {name}")
        print("Input shape:", inputs.shape)

        outputs[name] = {}

        for kernel_name, kernel in kernels.items():

            reference = convolution_reference(
                inputs,
                kernel
            )

            output = convolution_vectorized(
                inputs,
                kernel
            )

            np.testing.assert_allclose(
                output,
                reference,
                atol=1e-5,
                rtol=1e-5
            )

            outputs[name][kernel_name] = output

            print(f"\n  Kernel: {kernel_name}")
            print("  Output shape:", output.shape)
            print("  Minimum:", np.min(output))
            print("  Maximum:", np.max(output))
            print("  Mean:", np.mean(output))
            print("  Std:", np.std(output))

            print(
                "  Maximum difference:",
                np.max(
                    np.abs(output - reference)
                )
            )

    return outputs


# ==========================================
# Resource analysis
# ==========================================

def resource_analysis(inputs, kernel):

    H, W = inputs.shape
    KH, KW = kernel.shape

    OH = H - KH + 1
    OW = W - KW + 1

    weights = KH * KW
    parameters = weights + 1

    macs = OH * OW * weights

    print("\n--- Resource Requirements ---")

    print("Input dimensions:", (H, W))
    print("Kernel dimensions:", (KH, KW))
    print("Output dimensions:", (OH, OW))

    print("Number of weights:", weights)
    print("Number of biases: 1")
    print("Total parameters:", parameters)

    print("MACs per output:", weights)
    print("Total MACs:", macs)

    print(
        "FP32 parameter memory:",
        parameters * 4,
        "bytes"
    )

    print(
        "FP32 input memory:",
        H * W * 4,
        "bytes"
    )

    print(
        "FP32 output memory:",
        OH * OW * 4,
        "bytes"
    )

    print(
        "Estimated quantized parameter memory:",
        weights + 4,
        "bytes"
    )


# ==========================================
# Performance benchmarking
# ==========================================

def benchmark(inputs, kernel):

    print("\n--- Performance Benchmark ---")

    runs = 100

    functions = {
        "Reference": convolution_reference,
        "Vectorized": convolution_vectorized,
    }

    results = {}

    for name, function in functions.items():

        for _ in range(10):
            function(inputs, kernel)

        timings = []

        for _ in range(runs):

            start = time.perf_counter_ns()

            function(inputs, kernel)

            end = time.perf_counter_ns()

            timings.append(
                (end - start) / 1000
            )

        median = float(np.median(timings))

        p95 = float(
            np.percentile(timings, 95)
        )

        results[name] = median

        print(f"\n{name}")

        print(
            f"Median: {median:.3f} us"
        )

        print(
            f"P95: {p95:.3f} us"
        )

    print(
        "\nSpeedup:",
        f"{results['Reference'] / results['Vectorized']:.2f}x"
    )


# ==========================================
# Visualization
# ==========================================

def plot_feature_maps(
    samples,
    kernels,
    outputs
):

    num_columns = len(kernels) + 1

    fig, axes = plt.subplots(
        len(samples),
        num_columns,
        figsize=(17, 10),
        constrained_layout=True
    )

    for column in range(num_columns):

        if column == 0:

            arrays = list(samples.values())

            title = "Original MFCC"

        else:

            title = list(kernels)[column - 1]

            arrays = [
                outputs[name][title]
                for name in samples
            ]

        # Shared color scale across classes
        # for each feature map type.

        limit = max(
            float(np.max(np.abs(a)))
            for a in arrays
        )

        limit = max(limit, 1e-8)

        for row, (name, values) in enumerate(
            zip(samples, arrays)
        ):

            ax = axes[row, column]

            image = ax.imshow(
                values.T,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit
            )

            if row == 0:
                ax.set_title(title)

            ax.set_xlabel("Time frame")

            if column == 0:

                ax.set_ylabel(
                    f"{name}\nMFCC coefficient"
                )

            else:

                ax.set_ylabel(
                    "Output coefficient position"
                )

        fig.colorbar(
            image,
            ax=axes[:, column],
            shrink=0.75
        )

    fig.suptitle(
        "Convolution on Real MFCC Features",
        fontsize=16
    )

    output_dir = (
        RESULTS_DIR / "cnn_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        output_dir / "convolution_feature_maps.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("\nSaved:", path)

    plt.show()


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Convolution Fundamentals Experiment")
    print("===================================")

    verify_convolution()

    verify_special_cases()

    samples = load_mfcc_samples()

    kernels = create_kernels()

    outputs = mfcc_experiment(
        samples,
        kernels
    )

    inputs = samples["yes"]

    kernel = kernels["Temporal Difference"]

    verify_tensorflow(
        inputs,
        kernel
    )

    resource_analysis(
        inputs,
        kernel
    )

    benchmark(
        inputs,
        kernel
    )

    print("\nAll convolution tests passed!")

    plot_feature_maps(
        samples,
        kernels,
        outputs
    )


if __name__ == "__main__":
    main()