
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from scripts.project_paths import (
    NORMALIZED_DIR,
    RESULTS_DIR,
)


SEED = 42

CLASS_NAMES = [
    "yes",
    "unknown",
    "background",
]


# ==========================================
# Padding and output geometry
# ==========================================

def calculate_geometry(
    input_shape,
    kernel_shape,
    stride,
    padding
):

    h, w = input_shape
    kh, kw = kernel_shape
    sh, sw = stride

    padding = padding.upper()

    if padding == "SAME":

        oh = (h + sh - 1) // sh
        ow = (w + sw - 1) // sw

        ph = max(
            (oh - 1) * sh + kh - h,
            0
        )

        pw = max(
            (ow - 1) * sw + kw - w,
            0
        )

        top = ph // 2
        bottom = ph - top

        left = pw // 2
        right = pw - left

    elif padding == "VALID":

        oh = (h - kh) // sh + 1
        ow = (w - kw) // sw + 1

        top = bottom = left = right = 0

    else:

        raise ValueError("Invalid padding")

    if oh <= 0 or ow <= 0:

        raise ValueError(
            "Invalid output dimensions"
        )

    return (
        (oh, ow),
        (top, bottom, left, right)
    )


def prepare_depthwise(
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

    if inputs.ndim != 4:
        raise ValueError("Expected NHWC input")

    if kernel.ndim != 4:
        raise ValueError("Invalid kernel dimensions")

    if inputs.shape[-1] != kernel.shape[2]:
        raise ValueError("Channel mismatch")

    if len(stride) != 2 or min(stride) <= 0:
        raise ValueError("Invalid stride")

    if min(kernel.shape) <= 0:
        raise ValueError("Empty kernel")

    kh, kw, _, _ = kernel.shape

    output_shape, pads = calculate_geometry(
        inputs.shape[1:3],
        (kh, kw),
        stride,
        padding
    )

    top, bottom, left, right = pads

    padded = np.pad(
        inputs,
        (
            (0, 0),
            (top, bottom),
            (left, right),
            (0, 0)
        ),
        mode="constant"
    )

    return padded, kernel, output_shape


# ==========================================
# Reference depthwise convolution
# ==========================================

def depthwise_reference(
    inputs,
    kernel,
    stride=(1, 1),
    padding="VALID"
):

    padded, kernel, shape = prepare_depthwise(
        inputs,
        kernel,
        stride,
        padding
    )

    batch = padded.shape[0]

    kh, kw, channels, multiplier = kernel.shape

    oh, ow = shape
    sh, sw = stride

    output = np.empty(
        (
            batch,
            oh,
            ow,
            channels * multiplier
        ),
        dtype=np.float32
    )

    for b in range(batch):

        for i in range(oh):

            for j in range(ow):

                for c in range(channels):

                    patch = padded[
                        b,
                        i * sh:i * sh + kh,
                        j * sw:j * sw + kw,
                        c
                    ]

                    for m in range(multiplier):

                        index = c * multiplier + m

                        output[b, i, j, index] = (
                            np.sum(
                                patch * kernel[:, :, c, m]
                            )
                        )

    return output


# ==========================================
# Vectorized depthwise convolution
# ==========================================

def depthwise_conv2d(
    inputs,
    kernel,
    stride=(1, 1),
    padding="VALID"
):

    padded, kernel, shape = prepare_depthwise(
        inputs,
        kernel,
        stride,
        padding
    )

    kh, kw, channels, multiplier = kernel.shape

    sh, sw = stride
    oh, ow = shape

    # Window shape:
    # B, H, W, C, KH, KW

    windows = sliding_window_view(
        padded,
        (kh, kw),
        axis=(1, 2)
    )

    windows = windows[
        :,
        ::sh,
        ::sw,
        :,
        :,
        :
    ]

    windows = windows[:, :oh, :ow]

    # Sum only across spatial kernel axes.
    # Preserve channel and multiplier axes.

    output = np.einsum(
        "bijcuv,uvcm->bijcm",
        windows,
        kernel,
        optimize=True
    )

    return output.reshape(
        padded.shape[0],
        oh,
        ow,
        channels * multiplier
    )


# ==========================================
# Pointwise convolution
# ==========================================

def pointwise_conv2d(
    inputs,
    kernel,
    bias=None
):

    inputs = np.asarray(
        inputs,
        dtype=np.float32
    )

    kernel = np.asarray(
        kernel,
        dtype=np.float32
    )

    if inputs.ndim != 4:
        raise ValueError("Expected NHWC input")

    if kernel.ndim != 4:
        raise ValueError("Invalid pointwise kernel")

    if kernel.shape[:2] != (1, 1):
        raise ValueError("Expected 1x1 kernel")

    if inputs.shape[-1] != kernel.shape[2]:
        raise ValueError("Channel mismatch")

    output = inputs @ kernel[0, 0]

    if bias is not None:

        bias = np.asarray(
            bias,
            dtype=np.float32
        )

        if bias.shape != (kernel.shape[-1],):
            raise ValueError("Invalid bias shape")

        output = output + bias

    return output


# ==========================================
# Depthwise separable convolution
# ==========================================

def separable_conv2d(
    inputs,
    depthwise_kernel,
    pointwise_kernel,
    bias=None,
    stride=(1, 1),
    padding="VALID",
    return_intermediate=False
):

    intermediate = depthwise_conv2d(
        inputs,
        depthwise_kernel,
        stride,
        padding
    )

    output = pointwise_conv2d(
        intermediate,
        pointwise_kernel,
        bias
    )

    if return_intermediate:

        return output, intermediate

    return output


# ==========================================
# Equivalent standard convolution
# ==========================================

def equivalent_standard_kernel(
    depthwise_kernel,
    pointwise_kernel
):

    kh, kw, channels, multiplier = (
        depthwise_kernel.shape
    )

    output_channels = pointwise_kernel.shape[-1]

    pointwise = pointwise_kernel.reshape(
        channels,
        multiplier,
        output_channels
    )

    # W[u,v,c,o] =
    # sum_m D[u,v,c,m] * P[c,m,o]

    return np.einsum(
        "uvcm,cmo->uvco",
        depthwise_kernel,
        pointwise,
        optimize=True
    )


# ==========================================
# Resource calculation
# ==========================================

def calculate_resources(
    input_shape,
    output_channels,
    kernel_size=(3, 3),
    stride=(1, 1),
    padding="SAME",
    multiplier=1
):

    h, w, ci = input_shape

    kh, kw = kernel_size

    co = output_channels

    (oh, ow), _ = calculate_geometry(
        (h, w),
        kernel_size,
        stride,
        padding
    )

    intermediate_channels = ci * multiplier

    standard_weights = kh * kw * ci * co

    depthwise_weights = (
        kh * kw * intermediate_channels
    )

    pointwise_weights = (
        intermediate_channels * co
    )

    separable_weights = (
        depthwise_weights + pointwise_weights
    )

    spatial_positions = oh * ow

    input_elements = h * w * ci

    intermediate_elements = (
        spatial_positions
        * intermediate_channels
    )

    output_elements = spatial_positions * co

    standard_macs = (
        spatial_positions * standard_weights
    )

    depthwise_macs = (
        spatial_positions * depthwise_weights
    )

    pointwise_macs = (
        spatial_positions * pointwise_weights
    )

    separable_macs = (
        depthwise_macs + pointwise_macs
    )

    return {

        "input_shape": input_shape,

        "intermediate_shape": (
            oh,
            ow,
            intermediate_channels
        ),

        "output_shape": (oh, ow, co),

        "standard_parameters":
            standard_weights + co,

        "separable_parameters":
            separable_weights + co,

        "standard_macs":
            standard_macs,

        "depthwise_macs":
            depthwise_macs,

        "pointwise_macs":
            pointwise_macs,

        "separable_macs":
            separable_macs,

        "standard_int8_parameter_bytes":
            standard_weights + 4 * co,

        "separable_int8_parameter_bytes":
            separable_weights + 4 * co,

        "standard_peak_activation_elements":
            input_elements + output_elements,

        "separable_peak_activation_elements":
            max(
                input_elements + intermediate_elements,
                intermediate_elements + output_elements
            ),

        "mac_reduction":
            1 - separable_macs / standard_macs,
    }


# ==========================================
# Manual numerical verification
# ==========================================

def verify_manual():

    print("\n--- Manual Numerical Verification ---")

    inputs = np.array(
        [
            [
                [[1, 2], [2, 1]],
                [[0, 4], [3, 0]]
            ]
        ],
        dtype=np.float32
    )

    depthwise_kernel = np.ones(
        (2, 2, 2, 1),
        dtype=np.float32
    )

    depthwise_kernel[:, :, 1, 0] *= 2

    pointwise_kernel = np.array(
        [
            [
                [
                    [1, -1],
                    [0.5, 1]
                ]
            ]
        ],
        dtype=np.float32
    )

    bias = np.array(
        [0.5, -0.5],
        dtype=np.float32
    )

    expected_depthwise = np.array(
        [[[[6, 14]]]],
        dtype=np.float32
    )

    expected_output = np.array(
        [[[[13.5, 7.5]]]],
        dtype=np.float32
    )

    output, intermediate = separable_conv2d(
        inputs,
        depthwise_kernel,
        pointwise_kernel,
        bias,
        return_intermediate=True
    )

    reference = depthwise_reference(
        inputs,
        depthwise_kernel
    )

    print("Input shape:", inputs.shape)

    print(
        "Depthwise kernel shape:",
        depthwise_kernel.shape
    )

    print(
        "Pointwise kernel shape:",
        pointwise_kernel.shape
    )

    print(
        "Expected intermediate:",
        expected_depthwise
    )

    print("Actual intermediate:", intermediate)

    print("Expected output:", expected_output)

    print("Actual output:", output)

    np.testing.assert_allclose(
        reference,
        expected_depthwise
    )

    np.testing.assert_allclose(
        intermediate,
        expected_depthwise
    )

    np.testing.assert_allclose(
        output,
        expected_output
    )

    print("Manual verification passed!")


# ==========================================
# Channel independence
# ==========================================

def verify_channel_independence():

    print("\n--- Channel Independence ---")

    rng = np.random.default_rng(SEED)

    inputs = rng.normal(
        size=(2, 7, 5, 3)
    ).astype(np.float32)

    kernel = rng.normal(
        size=(3, 3, 3, 2)
    ).astype(np.float32)

    original = depthwise_conv2d(
        inputs,
        kernel,
        padding="SAME"
    )

    modified_inputs = inputs.copy()

    modified_inputs[:, :, :, 1] += 10

    modified = depthwise_conv2d(
        modified_inputs,
        kernel,
        padding="SAME"
    )

    # Channel 1 corresponds to output
    # channels 2 and 3.

    unaffected = [0, 1, 4, 5]

    np.testing.assert_array_equal(
        original[:, :, :, unaffected],
        modified[:, :, :, unaffected]
    )

    assert not np.allclose(
        original[:, :, :, 2:4],
        modified[:, :, :, 2:4]
    )

    print("Depth multiplier: 2")
    print("Unaffected channels verified!")
    print("Channel independence passed!")


# ==========================================
# TensorFlow numerical verification
# ==========================================

def verify_tensorflow():

    import tensorflow as tf

    print("\n--- TensorFlow Verification ---")

    rng = np.random.default_rng(SEED)

    cases = 0

    max_reference_error = 0.0
    max_depthwise_error = 0.0
    max_separable_error = 0.0
    max_equivalence_error = 0.0

    for batch in (1, 3):

        for channels in (1, 3, 8):

            for multiplier in (1, 2):

                for kernel_size in (
                    (2, 2),
                    (3, 3),
                    (3, 5)
                ):

                    for stride in (
                        (1, 1),
                        (2, 2),
                        (2, 1)
                    ):

                        for padding in (
                            "VALID",
                            "SAME"
                        ):

                            inputs = rng.normal(
                                size=(
                                    batch,
                                    9,
                                    7,
                                    channels
                                )
                            ).astype(np.float32)

                            kh, kw = kernel_size

                            dw_kernel = rng.normal(
                                0,
                                0.2,
                                size=(
                                    kh,
                                    kw,
                                    channels,
                                    multiplier
                                )
                            ).astype(np.float32)

                            pw_kernel = rng.normal(
                                0,
                                0.2,
                                size=(
                                    1,
                                    1,
                                    channels * multiplier,
                                    4
                                )
                            ).astype(np.float32)

                            bias = rng.normal(
                                0,
                                0.1,
                                size=4
                            ).astype(np.float32)

                            reference = (
                                depthwise_reference(
                                    inputs,
                                    dw_kernel,
                                    stride,
                                    padding
                                )
                            )

                            output, intermediate = (
                                separable_conv2d(
                                    inputs,
                                    dw_kernel,
                                    pw_kernel,
                                    bias,
                                    stride,
                                    padding,
                                    return_intermediate=True
                                )
                            )

                            tf_stride = [
                                1,
                                stride[0],
                                stride[1],
                                1
                            ]

                            tf_dw = tf.nn.depthwise_conv2d(
                                inputs,
                                dw_kernel,
                                strides=tf_stride,
                                padding=padding
                            ).numpy()

                            tf_output = (
                                tf.nn.separable_conv2d(
                                    inputs,
                                    dw_kernel,
                                    pw_kernel,
                                    strides=tf_stride,
                                    padding=padding
                                ).numpy()
                                + bias
                            )

                            standard_kernel = (
                                equivalent_standard_kernel(
                                    dw_kernel,
                                    pw_kernel
                                )
                            )

                            standard_output = (
                                tf.nn.conv2d(
                                    inputs,
                                    standard_kernel,
                                    strides=tf_stride,
                                    padding=padding
                                ).numpy()
                                + bias
                            )

                            comparisons = [
                                (
                                    intermediate,
                                    reference
                                ),
                                (
                                    intermediate,
                                    tf_dw
                                ),
                                (
                                    output,
                                    tf_output
                                ),
                                (
                                    output,
                                    standard_output
                                )
                            ]

                            errors = []

                            for actual, expected in comparisons:

                                np.testing.assert_allclose(
                                    actual,
                                    expected,
                                    atol=1e-5,
                                    rtol=1e-5
                                )

                                errors.append(
                                    float(
                                        np.max(
                                            np.abs(
                                                actual - expected
                                            )
                                        )
                                    )
                                )

                            max_reference_error = max(
                                max_reference_error,
                                errors[0]
                            )

                            max_depthwise_error = max(
                                max_depthwise_error,
                                errors[1]
                            )

                            max_separable_error = max(
                                max_separable_error,
                                errors[2]
                            )

                            max_equivalence_error = max(
                                max_equivalence_error,
                                errors[3]
                            )

                            cases += 1

    print("Total test cases:", cases)

    print(
        "Maximum reference difference:",
        max_reference_error
    )

    print(
        "Maximum TensorFlow depthwise difference:",
        max_depthwise_error
    )

    print(
        "Maximum TensorFlow separable difference:",
        max_separable_error
    )

    print(
        "Maximum standard equivalence difference:",
        max_equivalence_error
    )

    print("TensorFlow verification passed!")


# ==========================================
# Architecture resource analysis
# ==========================================

def architecture_analysis():

    import tensorflow as tf

    print("\n--- Architecture Resource Analysis ---")

    configurations = [

        (
            "Conv 2",
            (49, 13, 8),
            16
        ),

        (
            "Conv 3",
            (25, 7, 16),
            32
        )
    ]

    results = {}

    for name, shape, channels in configurations:

        result = calculate_resources(
            shape,
            channels,
            stride=(2, 2)
        )

        results[name] = result

        print(f"\n{name}")

        for key, value in result.items():

            print(f"  {key}: {value}")

    # First convolution and dense head
    # remain unchanged.

    fixed_parameters = 80 + 99

    fixed_macs = 45864 + 96

    fixed_int8_bytes = 104 + 108

    standard_parameters = (
        fixed_parameters
        + sum(
            r["standard_parameters"]
            for r in results.values()
        )
    )

    separable_parameters = (
        fixed_parameters
        + sum(
            r["separable_parameters"]
            for r in results.values()
        )
    )

    standard_macs = (
        fixed_macs
        + sum(
            r["standard_macs"]
            for r in results.values()
        )
    )

    separable_macs = (
        fixed_macs
        + sum(
            r["separable_macs"]
            for r in results.values()
        )
    )

    standard_bytes = (
        fixed_int8_bytes
        + sum(
            r["standard_int8_parameter_bytes"]
            for r in results.values()
        )
    )

    separable_bytes = (
        fixed_int8_bytes
        + sum(
            r["separable_int8_parameter_bytes"]
            for r in results.values()
        )
    )

    standard_peak = max(
        637 + 5096,
        *[
            r["standard_peak_activation_elements"]
            for r in results.values()
        ]
    )

    separable_peak = max(
        637 + 5096,
        *[
            r["separable_peak_activation_elements"]
            for r in results.values()
        ]
    )

    summary = {

        "standard_parameters":
            standard_parameters,

        "separable_parameters":
            separable_parameters,

        "standard_macs":
            standard_macs,

        "separable_macs":
            separable_macs,

        "standard_int8_parameter_bytes":
            standard_bytes,

        "separable_int8_parameter_bytes":
            separable_bytes,

        "standard_peak_int8_activations":
            standard_peak,

        "separable_peak_int8_activations":
            separable_peak,

        "mac_reduction":
            1 - separable_macs / standard_macs,
    }

    print("\n--- Complete Architecture ---")

    for key, value in summary.items():

        print(f"{key}: {value}")

    assert standard_parameters == 5987
    assert separable_parameters == 1083

    assert standard_macs == 487176
    assert separable_macs == 115072

    assert standard_bytes == 6164
    assert separable_bytes == 1260

    assert standard_peak == 7896
    assert separable_peak == 6496

    # Independent Keras parameter verification.

    model = tf.keras.Sequential([

        tf.keras.Input(
            shape=(49, 13, 1)
        ),

        tf.keras.layers.Conv2D(
            8,
            3,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.SeparableConv2D(
            16,
            3,
            strides=2,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.SeparableConv2D(
            32,
            3,
            strides=2,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Dense(3)
    ])

    assert model.count_params() == separable_parameters

    assert model.output_shape == (None, 3)

    print("Keras parameter verification passed!")

    return results, summary


# ==========================================
# Real MFCC experiment
# ==========================================

def real_mfcc_experiment():

    import tensorflow as tf

    print("\n--- Real MFCC Experiment ---")

    rng = np.random.default_rng(SEED)

    with np.load(
        NORMALIZED_DIR / "train.npz",
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    indices = [
        np.flatnonzero(y == c)[0]
        for c in range(3)
    ]

    inputs = X[indices]

    first_kernel = rng.normal(
        0,
        np.sqrt(2 / 9),
        size=(3, 3, 1, 8)
    ).astype(np.float32)

    first_output = tf.nn.conv2d(
        inputs,
        first_kernel,
        strides=1,
        padding="SAME"
    ).numpy()

    first_output = np.maximum(
        first_output,
        0
    )

    dw_kernel = rng.normal(
        0,
        np.sqrt(2 / 9),
        size=(3, 3, 8, 1)
    ).astype(np.float32)

    pw_kernel = rng.normal(
        0,
        np.sqrt(2 / 8),
        size=(1, 1, 8, 16)
    ).astype(np.float32)

    bias = np.zeros(
        16,
        dtype=np.float32
    )

    output, intermediate = separable_conv2d(
        first_output,
        dw_kernel,
        pw_kernel,
        bias,
        stride=(2, 2),
        padding="SAME",
        return_intermediate=True
    )

    output = np.maximum(output, 0)

    print("MFCC input:", inputs.shape)

    print("First convolution:", first_output.shape)

    print("Depthwise output:", intermediate.shape)

    print("Pointwise output:", output.shape)

    for i, name in enumerate(CLASS_NAMES):

        print(f"\nClass: {name}")

        print(
            "Depthwise std:",
            np.std(intermediate[i])
        )

        print(
            "Pointwise std:",
            np.std(output[i])
        )

        print(
            "Zero activation percentage:",
            100 * np.mean(output[i] == 0)
        )

    assert np.all(np.isfinite(output))

    print("\nReal MFCC verification passed!")

    return (
        first_output,
        intermediate,
        output,
        dw_kernel,
        pw_kernel,
        bias
    )


# ==========================================
# Performance benchmark
# ==========================================

def benchmark(
    inputs,
    dw_kernel,
    pw_kernel,
    bias
):

    import tensorflow as tf

    print("\n--- Performance Benchmark ---")

    inputs = inputs[:1]

    standard_kernel = equivalent_standard_kernel(
        dw_kernel,
        pw_kernel
    )

    def reference():

        intermediate = depthwise_reference(
            inputs,
            dw_kernel,
            stride=(2, 2),
            padding="SAME"
        )

        return pointwise_conv2d(
            intermediate,
            pw_kernel,
            bias
        )

    def vectorized():

        return separable_conv2d(
            inputs,
            dw_kernel,
            pw_kernel,
            bias,
            stride=(2, 2),
            padding="SAME"
        )

    def tf_standard():

        return (
            tf.nn.conv2d(
                inputs,
                standard_kernel,
                strides=[1, 2, 2, 1],
                padding="SAME"
            ).numpy()
            + bias
        )

    def tf_separable():

        return (
            tf.nn.separable_conv2d(
                inputs,
                dw_kernel,
                pw_kernel,
                strides=[1, 2, 2, 1],
                padding="SAME"
            ).numpy()
            + bias
        )

    functions = {

        "NumPy reference":
            reference,

        "NumPy vectorized":
            vectorized,

        "TensorFlow standard":
            tf_standard,

        "TensorFlow separable":
            tf_separable,
    }

    expected = vectorized()

    results = {}

    for name, function in functions.items():

        np.testing.assert_allclose(
            function(),
            expected,
            atol=1e-5,
            rtol=1e-5
        )

        for _ in range(5):

            function()

        times = []

        for _ in range(100):

            start = time.perf_counter_ns()

            function()

            end = time.perf_counter_ns()

            times.append(
                (end - start) / 1000
            )

        median = float(np.median(times))

        p95 = float(np.percentile(times, 95))

        results[name] = {

            "median_us": median,

            "p95_us": p95,
        }

        print(
            f"{name:<24}"
            f"Median: {median:>10.3f} us  "
            f"P95: {p95:>10.3f} us"
        )

    speedup = (
        results["NumPy reference"]["median_us"]
        / results["NumPy vectorized"]["median_us"]
    )

    print(f"\nNumPy speedup: {speedup:.2f}x")

    return results


# ==========================================
# Visualization
# ==========================================

def plot_feature_maps(
    inputs,
    intermediate,
    output,
    output_dir
):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(12, 12),
        constrained_layout=True
    )

    tensors = [
        inputs,
        intermediate,
        output
    ]

    titles = [
        "Input activation",
        "Depthwise activation",
        "Pointwise + ReLU"
    ]

    for row, name in enumerate(CLASS_NAMES):

        for col, tensor in enumerate(tensors):

            image = axes[row, col].imshow(
                tensor[row, :, :, 0],
                aspect="auto",
                origin="lower",
                cmap="viridis"
            )

            axes[row, col].set_title(
                f"{name}: {titles[col]}"
            )

            axes[row, col].set_xlabel(
                "Coefficient-axis position"
            )

            axes[row, col].set_ylabel(
                "Temporal position"
            )

            fig.colorbar(
                image,
                ax=axes[row, col],
                shrink=0.8
            )

    fig.suptitle(
        "Depthwise Separable Feature Extraction"
    )

    path = (
        output_dir
        / "depthwise_feature_maps.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


def plot_resources(
    results,
    summary,
    output_dir
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        constrained_layout=True
    )

    names = list(results)

    positions = np.arange(len(names))

    width = 0.35

    standard = [
        results[n]["standard_macs"]
        for n in names
    ]

    depthwise = [
        results[n]["depthwise_macs"]
        for n in names
    ]

    pointwise = [
        results[n]["pointwise_macs"]
        for n in names
    ]

    ax = axes[0, 0]

    ax.bar(
        positions - width / 2,
        standard,
        width,
        label="Standard"
    )

    ax.bar(
        positions + width / 2,
        depthwise,
        width,
        label="Depthwise"
    )

    ax.bar(
        positions + width / 2,
        pointwise,
        width,
        bottom=depthwise,
        label="Pointwise"
    )

    ax.set_xticks(positions, names)

    ax.set_title("Layer MAC distribution")

    ax.legend()

    metrics = [

        (
            "parameters",
            "Total trainable parameters"
        ),

        (
            "macs",
            "Total MACs"
        ),

        (
            "peak_int8_activations",
            "Peak INT8 live activation bytes"
        )
    ]

    for ax, (key, title) in zip(
        axes.flat[1:],
        metrics
    ):

        values = [

            summary[f"standard_{key}"],

            summary[f"separable_{key}"]
        ]

        bars = ax.bar(
            ["Standard CNN", "DS-CNN"],
            values,
            color=[
                "tab:blue",
                "tab:green"
            ]
        )

        ax.bar_label(
            bars,
            padding=3,
            fmt="%.0f"
        )

        ax.set_title(title)

        ax.set_ylim(
            0,
            max(values) * 1.2
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "Depthwise Separable CNN Resource Comparison"
    )

    path = (
        output_dir
        / "depthwise_complexity.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


# ==========================================
# Main
# ==========================================

def main():

    print("Depthwise Separable Convolution Experiment")
    print("=========================================")

    verify_manual()

    verify_channel_independence()

    verify_tensorflow()

    resources, summary = architecture_analysis()

    (
        inputs,
        intermediate,
        output,
        dw_kernel,
        pw_kernel,
        bias
    ) = real_mfcc_experiment()

    timings = benchmark(
        inputs,
        dw_kernel,
        pw_kernel,
        bias
    )

    output_dir = (
        RESULTS_DIR / "cnn_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {

        "assumptions": {

            "depth_multiplier": 1,

            "depthwise_bias": False,

            "pointwise_bias": True,

            "intermediate_activation": False,

            "quantization_metadata_included": False,

            "scratch_memory_included": False,

            "trained_weights": False,
        },

        "layers": resources,

        "architecture": summary,

        "benchmark": timings,
    }

    path = (
        output_dir
        / "depthwise_results.json"
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nSaved:", path)

    plot_feature_maps(
        inputs,
        intermediate,
        output,
        output_dir
    )

    plot_resources(
        resources,
        summary,
        output_dir
    )

    print(
        "\nAll depthwise separable "
        "convolution tests passed!"
    )

    plt.show()


if __name__ == "__main__":
    main()
