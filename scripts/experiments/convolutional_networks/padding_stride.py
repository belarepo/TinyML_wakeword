import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from scripts.project_paths import RESULTS_DIR

from scripts.experiments.convolutional_networks.convolution import (
    load_mfcc_samples,
    create_kernels,
    convolution_reference,
    convolution_vectorized,
)


# ==========================================
# Stride validation
# ==========================================

def normalize_stride(stride):

    if isinstance(stride, (int, np.integer)):
        stride = (stride, stride)

    if len(stride) != 2:
        raise ValueError("Expected two stride values")

    if not all(
        isinstance(s, (int, np.integer))
        for s in stride
    ):
        raise ValueError("Stride must contain integers")

    sh, sw = stride

    if sh <= 0 or sw <= 0:
        raise ValueError("Stride must be positive")

    return sh, sw


# ==========================================
# Output dimensions and padding
# ==========================================

def calculate_geometry(
    input_shape,
    kernel_shape,
    stride=1,
    padding="VALID"
):

    H, W = input_shape
    KH, KW = kernel_shape

    sh, sw = normalize_stride(stride)

    padding = padding.upper()

    if min(H, W, KH, KW) <= 0:
        raise ValueError("Invalid dimensions")

    if padding == "VALID":

        top = bottom = left = right = 0

        OH = (H - KH) // sh + 1
        OW = (W - KW) // sw + 1

    elif padding == "SAME":

        OH = (H + sh - 1) // sh
        OW = (W + sw - 1) // sw

        pad_h = max(
            (OH - 1) * sh + KH - H,
            0
        )

        pad_w = max(
            (OW - 1) * sw + KW - W,
            0
        )

        top = pad_h // 2
        bottom = pad_h - top

        left = pad_w // 2
        right = pad_w - left

    else:

        raise ValueError(
            "Padding must be VALID or SAME"
        )

    if OH <= 0 or OW <= 0:
        raise ValueError("Invalid output dimensions")

    return (
        (OH, OW),
        ((top, bottom), (left, right))
    )


# ==========================================
# Input preparation
# ==========================================

def prepare_inputs(
    inputs,
    kernel,
    stride,
    padding
):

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

    if not np.all(np.isfinite(inputs)):
        raise ValueError("Invalid input values")

    if not np.all(np.isfinite(kernel)):
        raise ValueError("Invalid kernel values")

    output_shape, pad = calculate_geometry(
        inputs.shape,
        kernel.shape,
        stride,
        padding
    )

    if any(p for axis in pad for p in axis):

        padded = np.pad(
            inputs,
            pad,
            mode="constant",
            constant_values=0
        )

    else:

        padded = inputs

    return padded, kernel, output_shape


# ==========================================
# Reference implementation
# ==========================================

def convolution_strided_reference(
    inputs,
    kernel,
    stride=1,
    padding="VALID",
    bias=0.0
):

    sh, sw = normalize_stride(stride)

    padded, kernel, output_shape = prepare_inputs(
        inputs,
        kernel,
        stride,
        padding
    )

    OH, OW = output_shape
    KH, KW = kernel.shape

    output = np.empty(
        output_shape,
        dtype=np.float32
    )

    for i in range(OH):

        for j in range(OW):

            accumulator = np.float32(0.0)

            row = i * sh
            col = j * sw

            for m in range(KH):

                for n in range(KW):

                    accumulator += (
                        padded[row + m, col + n]
                        * kernel[m, n]
                    )

            output[i, j] = (
                accumulator + np.float32(bias)
            )

    return output


# ==========================================
# Vectorized implementation
# ==========================================

def convolution_strided(
    inputs,
    kernel,
    stride=1,
    padding="VALID",
    bias=0.0
):

    sh, sw = normalize_stride(stride)

    padded, kernel, output_shape = prepare_inputs(
        inputs,
        kernel,
        stride,
        padding
    )

    windows = sliding_window_view(
        padded,
        kernel.shape
    )

    windows = windows[::sh, ::sw]

    output = np.einsum(
        "ijmn,mn->ij",
        windows,
        kernel
    )

    output = output + np.float32(bias)

    if output.shape != output_shape:
        raise RuntimeError(
            "Unexpected output dimensions"
        )

    return output


# ==========================================
# Manual numerical verification
# ==========================================

def verify_manual_cases():

    print("\n--- Manual Numerical Verification ---")

    inputs = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ], dtype=np.float32)

    kernel = np.ones(
        (3, 3),
        dtype=np.float32
    )

    expected_cases = [
        (
            "VALID",
            (1, 1),
            [[45]]
        ),
        (
            "SAME",
            (1, 1),
            [
                [12, 21, 16],
                [27, 45, 33],
                [24, 39, 28],
            ]
        ),
        (
            "SAME",
            (2, 2),
            [
                [12, 16],
                [24, 28],
            ]
        ),
    ]

    for padding, stride, expected in expected_cases:

        output = convolution_strided(
            inputs,
            kernel,
            stride,
            padding
        )

        np.testing.assert_allclose(
            output,
            expected,
            atol=1e-6
        )

        print(f"\n{padding}, stride={stride}")
        print(output)

    print("\nManual verification passed!")


# ==========================================
# Backward compatibility
# ==========================================

def verify_previous_implementation():

    print("\n--- Previous Implementation Verification ---")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(49, 13)
    ).astype(np.float32)

    kernel = rng.normal(
        size=(3, 3)
    ).astype(np.float32)

    previous_reference = convolution_reference(
        inputs,
        kernel
    )

    previous_vectorized = convolution_vectorized(
        inputs,
        kernel
    )

    new_reference = convolution_strided_reference(
        inputs,
        kernel,
        stride=1,
        padding="VALID"
    )

    new_vectorized = convolution_strided(
        inputs,
        kernel,
        stride=1,
        padding="VALID"
    )

    np.testing.assert_allclose(
        previous_reference,
        new_reference,
        atol=1e-6
    )

    np.testing.assert_allclose(
        previous_vectorized,
        new_vectorized,
        atol=1e-6
    )

    print("Backward compatibility passed!")


# ==========================================
# TensorFlow reference verification
# ==========================================

def verify_tensorflow():

    import tensorflow as tf

    print("\n--- TensorFlow Verification ---")

    rng = np.random.default_rng(42)

    input_shapes = [
        (49, 13),
        (10, 8),
        (11, 9),
    ]

    kernel_shapes = [
        (1, 1),
        (2, 2),
        (3, 3),
        (3, 5),
        (4, 2),
    ]

    strides = [
        (1, 1),
        (2, 2),
        (2, 1),
        (1, 2),
        (3, 2),
    ]

    paddings = [
        "VALID",
        "SAME",
    ]

    total_cases = 0
    maximum_reference_error = 0.0
    maximum_tf_error = 0.0

    bias = np.float32(0.25)

    for input_shape in input_shapes:

        inputs = rng.normal(
            size=input_shape
        ).astype(np.float32)

        for kernel_shape in kernel_shapes:

            kernel = rng.normal(
                size=kernel_shape
            ).astype(np.float32)

            for stride in strides:

                sh, sw = stride

                for padding in paddings:

                    reference = (
                        convolution_strided_reference(
                            inputs,
                            kernel,
                            stride,
                            padding,
                            bias
                        )
                    )

                    optimized = convolution_strided(
                        inputs,
                        kernel,
                        stride,
                        padding,
                        bias
                    )

                    tf_output = tf.nn.conv2d(
                        inputs[None, :, :, None],
                        kernel[:, :, None, None],
                        strides=[1, sh, sw, 1],
                        padding=padding
                    )

                    tf_output = (
                        tf_output.numpy()[0, :, :, 0]
                        + bias
                    )

                    np.testing.assert_allclose(
                        optimized,
                        reference,
                        atol=1e-5,
                        rtol=1e-5
                    )

                    np.testing.assert_allclose(
                        optimized,
                        tf_output,
                        atol=1e-5,
                        rtol=1e-5
                    )

                    reference_error = float(
                        np.max(
                            np.abs(optimized - reference)
                        )
                    )

                    tf_error = float(
                        np.max(
                            np.abs(optimized - tf_output)
                        )
                    )

                    maximum_reference_error = max(
                        maximum_reference_error,
                        reference_error
                    )

                    maximum_tf_error = max(
                        maximum_tf_error,
                        tf_error
                    )

                    total_cases += 1

    print("Total test cases:", total_cases)

    print(
        "Maximum reference difference:",
        maximum_reference_error
    )

    print(
        "Maximum TensorFlow difference:",
        maximum_tf_error
    )

    print("TensorFlow verification passed!")


# ==========================================
# Experimental configurations
# ==========================================

CONFIGURATIONS = [
    ("VALID", (1, 1)),
    ("SAME",  (1, 1)),
    ("VALID", (2, 2)),
    ("SAME",  (2, 2)),
    ("SAME",  (2, 1)),
    ("SAME",  (1, 2)),
]


# ==========================================
# Resource analysis
# ==========================================

def resource_analysis(inputs, kernel):

    print("\n--- Resource Analysis ---")

    print("Input dimensions:", inputs.shape)
    print("Kernel dimensions:", kernel.shape)
    print("Number of filters: 1")

    print()

    print(
        f"{'Padding':<8}"
        f"{'Stride':<10}"
        f"{'Output':<12}"
        f"{'Pad TBLR':<16}"
        f"{'MACs':>8}"
        f"{'FP32 B':>10}"
        f"{'INT8 B':>10}"
    )

    print("-" * 74)

    for padding, stride in CONFIGURATIONS:

        shape, pad = calculate_geometry(
            inputs.shape,
            kernel.shape,
            stride,
            padding
        )

        OH, OW = shape

        elements = OH * OW

        macs = elements * kernel.size

        pad_flat = (
            pad[0][0],
            pad[0][1],
            pad[1][0],
            pad[1][1]
        )

        print(
            f"{padding:<8}"
            f"{str(stride):<10}"
            f"{str(shape):<12}"
            f"{str(pad_flat):<16}"
            f"{macs:>8}"
            f"{elements * 4:>10}"
            f"{elements:>10}"
        )

    print(
        "\nParameters per filter:",
        kernel.size + 1
    )

    print(
        "FP32 parameter memory:",
        (kernel.size + 1) * 4,
        "bytes"
    )


# ==========================================
# Benchmark
# ==========================================

def benchmark(inputs, kernel):

    print("\n--- Performance Benchmark ---")

    runs = 500

    print(
        f"{'Padding':<8}"
        f"{'Stride':<10}"
        f"{'Median (us)':>15}"
        f"{'P95 (us)':>15}"
    )

    print("-" * 48)

    for padding, stride in CONFIGURATIONS:

        for _ in range(20):

            convolution_strided(
                inputs,
                kernel,
                stride,
                padding
            )

        timings = []

        for _ in range(runs):

            start = time.perf_counter_ns()

            convolution_strided(
                inputs,
                kernel,
                stride,
                padding
            )

            end = time.perf_counter_ns()

            timings.append(
                (end - start) / 1000
            )

        median = np.median(timings)
        p95 = np.percentile(timings, 95)

        print(
            f"{padding:<8}"
            f"{str(stride):<10}"
            f"{median:>15.3f}"
            f"{p95:>15.3f}"
        )


# ==========================================
# Real MFCC experiments
# ==========================================

def mfcc_experiment(samples, kernel):

    print("\n--- Real MFCC Experiment ---")

    results = {}

    for name, inputs in samples.items():

        results[name] = {}

        print(f"\nClass: {name}")

        for padding, stride in CONFIGURATIONS:

            output = convolution_strided(
                inputs,
                kernel,
                stride,
                padding
            )

            assert np.all(np.isfinite(output))

            results[name][
                (padding, stride)
            ] = output

            print(
                f"  {padding:<6} "
                f"stride={stride} "
                f"shape={str(output.shape):<10} "
                f"std={np.std(output):.6f}"
            )

    return results


# ==========================================
# Visualization
# ==========================================

def plot_results(samples, results):

    columns = len(CONFIGURATIONS) + 1

    fig, axes = plt.subplots(
        len(samples),
        columns,
        figsize=(21, 9),
        constrained_layout=True
    )

    input_limit = max(
        float(np.max(np.abs(x)))
        for x in samples.values()
    )

    output_limit = max(
        float(np.max(np.abs(output)))
        for class_results in results.values()
        for output in class_results.values()
    )

    input_limit = max(input_limit, 1e-8)
    output_limit = max(output_limit, 1e-8)

    for row, (name, inputs) in enumerate(
        samples.items()
    ):

        input_image = axes[row, 0].imshow(
            inputs.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-input_limit,
            vmax=input_limit
        )

        axes[row, 0].set_ylabel(
            f"{name}\nMFCC coefficient"
        )

        axes[row, 0].set_xlabel("Time frame")

        if row == 0:
            axes[row, 0].set_title("Original MFCC")

        for col, config in enumerate(
            CONFIGURATIONS,
            start=1
        ):

            padding, stride = config

            output = results[name][config]

            ax = axes[row, col]

            output_image = ax.imshow(
                output.T,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="RdBu_r",
                vmin=-output_limit,
                vmax=output_limit
            )

            if row == 0:

                ax.set_title(
                    f"{padding}\n"
                    f"Stride {stride}"
                )

            ax.set_xlabel(
                f"Output: {output.shape}"
            )

    fig.colorbar(
        input_image,
        ax=axes[:, 0],
        shrink=0.7
    )

    fig.colorbar(
        output_image,
        ax=axes[:, 1:],
        shrink=0.7
    )

    fig.suptitle(
        "Effects of Padding and Stride on MFCC Convolution",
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
        output_dir / "padding_stride_feature_maps.png"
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

    print("Padding and Stride Experiment")
    print("=============================")

    verify_manual_cases()

    verify_previous_implementation()

    verify_tensorflow()

    samples = load_mfcc_samples()

    kernel = create_kernels()[
        "Temporal Difference"
    ]

    inputs = samples["yes"]

    resource_analysis(
        inputs,
        kernel
    )

    benchmark(
        inputs,
        kernel
    )

    results = mfcc_experiment(
        samples,
        kernel
    )

    print("\nAll padding and stride tests passed!")

    plot_results(
        samples,
        results
    )


if __name__ == "__main__":
    main()