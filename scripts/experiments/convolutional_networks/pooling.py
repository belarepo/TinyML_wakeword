import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from scripts.project_paths import RESULTS_DIR

from scripts.experiments.convolutional_networks.padding_stride import (
    calculate_geometry,
    normalize_stride,
)

from scripts.experiments.convolutional_networks.convolution import (
    load_mfcc_samples,
)

from scripts.experiments.convolutional_networks.conv2d import (
    create_random_layer,
)


# ==========================================
# Base pooling layer
# ==========================================

class Pooling2D:

    def __init__(
        self,
        pool_size=2,
        stride=None,
        padding="VALID",
        mode="max"
    ):

        self.pool_size = normalize_stride(pool_size)

        self.stride = normalize_stride(
            pool_size if stride is None else stride
        )

        self.padding = padding.upper()
        self.mode = mode.lower()

        if self.padding not in ("VALID", "SAME"):
            raise ValueError("Invalid padding")

        if self.mode not in ("max", "avg"):
            raise ValueError("Invalid pooling mode")

    @property
    def num_parameters(self):
        return 0

    @property
    def parameter_memory(self):
        return 0

    def output_shape(self, input_shape):

        if len(input_shape) != 4:
            raise ValueError("Expected NHWC shape")

        N, H, W, C = input_shape

        spatial_shape, _ = calculate_geometry(
            (H, W),
            self.pool_size,
            self.stride,
            self.padding
        )

        OH, OW = spatial_shape

        return N, OH, OW, C

    def prepare_inputs(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.ndim != 4:
            raise ValueError("Expected NHWC input")

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Non-finite input")

        expected_shape = self.output_shape(
            inputs.shape
        )

        _, H, W, _ = inputs.shape

        _, pad = calculate_geometry(
            (H, W),
            self.pool_size,
            self.stride,
            self.padding
        )

        return inputs, expected_shape, pad

    def forward(self, inputs):

        inputs, expected_shape, pad = (
            self.prepare_inputs(inputs)
        )

        kh, kw = self.pool_size
        sh, sw = self.stride

        padding = (
            (0, 0),
            pad[0],
            pad[1],
            (0, 0)
        )

        has_padding = any(
            p for axis in pad for p in axis
        )

        if self.mode == "max":

            # Negative infinity prevents padded
            # positions from becoming maxima.

            padded = (
                np.pad(
                    inputs,
                    padding,
                    mode="constant",
                    constant_values=-np.inf
                )
                if has_padding
                else inputs
            )

        else:

            padded = (
                np.pad(
                    inputs,
                    padding,
                    mode="constant",
                    constant_values=0
                )
                if has_padding
                else inputs
            )

        windows = sliding_window_view(
            padded,
            (kh, kw),
            axis=(1, 2)
        )

        windows = windows[
            :, ::sh, ::sw, :, :, :
        ]

        if self.mode == "max":

            output = np.max(
                windows,
                axis=(-2, -1)
            )

        elif not has_padding:

            output = np.mean(
                windows,
                axis=(-2, -1),
                dtype=np.float32
            )

        else:

            # Count valid positions in each window.
            # TensorFlow excludes padding from
            # the average pooling denominator.

            mask = np.ones(
                (1, inputs.shape[1],
                 inputs.shape[2], 1),
                dtype=np.float32
            )

            mask = np.pad(
                mask,
                padding,
                mode="constant",
                constant_values=0
            )

            mask_windows = sliding_window_view(
                mask,
                (kh, kw),
                axis=(1, 2)
            )

            mask_windows = mask_windows[
                :, ::sh, ::sw, :, :, :
            ]

            counts = np.sum(
                mask_windows,
                axis=(-2, -1),
                dtype=np.float32
            )

            sums = np.sum(
                windows,
                axis=(-2, -1),
                dtype=np.float32
            )

            output = sums / counts

        if output.shape != expected_shape:
            raise RuntimeError(
                "Unexpected pooling output shape"
            )

        return output

    def forward_reference(self, inputs):

        inputs, expected_shape, pad = (
            self.prepare_inputs(inputs)
        )

        N, H, W, C = inputs.shape
        _, OH, OW, _ = expected_shape

        kh, kw = self.pool_size
        sh, sw = self.stride

        top = pad[0][0]
        left = pad[1][0]

        output = np.empty(
            expected_shape,
            dtype=np.float32
        )

        for n in range(N):

            for i in range(OH):

                for j in range(OW):

                    row = i * sh - top
                    col = j * sw - left

                    patch = inputs[
                        n,
                        max(row, 0):min(row + kh, H),
                        max(col, 0):min(col + kw, W),
                        :
                    ]

                    for c in range(C):

                        values = patch[:, :, c]

                        if self.mode == "max":

                            output[n, i, j, c] = (
                                np.max(values)
                            )

                        else:

                            output[n, i, j, c] = (
                                np.mean(
                                    values,
                                    dtype=np.float32
                                )
                            )

        return output


# ==========================================
# Max pooling
# ==========================================

class MaxPooling2D(Pooling2D):

    def __init__(
        self,
        pool_size=2,
        stride=None,
        padding="VALID"
    ):

        super().__init__(
            pool_size,
            stride,
            padding,
            mode="max"
        )


# ==========================================
# Average pooling
# ==========================================

class AveragePooling2D(Pooling2D):

    def __init__(
        self,
        pool_size=2,
        stride=None,
        padding="VALID"
    ):

        super().__init__(
            pool_size,
            stride,
            padding,
            mode="avg"
        )


# ==========================================
# Global average pooling
# ==========================================

class GlobalAveragePooling2D:

    @property
    def num_parameters(self):
        return 0

    @property
    def parameter_memory(self):
        return 0

    def output_shape(self, input_shape):

        if len(input_shape) != 4:
            raise ValueError("Expected NHWC shape")

        return input_shape[0], input_shape[-1]

    def forward(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.ndim != 4:
            raise ValueError("Expected NHWC input")

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Non-finite input")

        return np.mean(
            inputs,
            axis=(1, 2),
            dtype=np.float32
        )

    def forward_reference(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        N, H, W, C = inputs.shape

        output = np.empty(
            (N, C),
            dtype=np.float32
        )

        for n in range(N):

            for c in range(C):

                output[n, c] = np.mean(
                    inputs[n, :, :, c],
                    dtype=np.float32
                )

        return output


# ==========================================
# Manual verification
# ==========================================

def verify_manual():

    print("\n--- Manual Numerical Verification ---")

    matrix = np.array([
        [1, 3, 2, 4],
        [5, 6, 1, 2],
        [3, 2, 8, 7],
        [1, 4, 2, 5]
    ], dtype=np.float32)

    inputs = matrix[None, :, :, None]

    max_pool = MaxPooling2D(2, 2)
    avg_pool = AveragePooling2D(2, 2)
    gap = GlobalAveragePooling2D()

    max_output = max_pool.forward(
        inputs
    )[0, :, :, 0]

    avg_output = avg_pool.forward(
        inputs
    )[0, :, :, 0]

    gap_output = gap.forward(inputs)

    expected_max = np.array([
        [6, 4],
        [4, 8]
    ], dtype=np.float32)

    expected_avg = np.array([
        [3.75, 2.25],
        [2.50, 5.50]
    ], dtype=np.float32)

    print("Input:")
    print(matrix)

    print("\nMax pooling:")
    print(max_output)

    print("\nAverage pooling:")
    print(avg_output)

    print("\nGlobal average pooling:")
    print(gap_output)

    np.testing.assert_allclose(
        max_output,
        expected_max
    )

    np.testing.assert_allclose(
        avg_output,
        expected_avg
    )

    np.testing.assert_allclose(
        gap_output,
        [[3.5]]
    )

    print("Manual verification passed!")


# ==========================================
# Padding and channel edge cases
# ==========================================

def verify_special_cases():

    print("\n--- Special Cases ---")

    # Negative inputs must not be replaced
    # by zero at padded boundaries.

    negative = -np.ones(
        (1, 3, 3, 1),
        dtype=np.float32
    )

    max_pool = MaxPooling2D(
        2, 2, padding="SAME"
    )

    np.testing.assert_allclose(
        max_pool.forward(negative),
        -1.0
    )

    print("Negative max pooling: passed")

    # Padding must not reduce the average
    # of a constant feature map.

    constant = np.full(
        (1, 3, 3, 2),
        5.0,
        dtype=np.float32
    )

    avg_pool = AveragePooling2D(
        2, 2, padding="SAME"
    )

    np.testing.assert_allclose(
        avg_pool.forward(constant),
        5.0
    )

    print("Average padding semantics: passed")

    # Independent channels.

    channels = np.zeros(
        (2, 4, 4, 3),
        dtype=np.float32
    )

    channels[:, :, :, 0] = 1
    channels[:, :, :, 1] = 5
    channels[:, :, :, 2] = 10

    gap = GlobalAveragePooling2D()

    np.testing.assert_allclose(
        gap.forward(channels),
        [[1, 5, 10], [1, 5, 10]]
    )

    print("Channel independence: passed")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(4, 11, 9, 3)
    ).astype(np.float32)

    for layer in (
        MaxPooling2D(3, 2, "SAME"),
        AveragePooling2D(3, 2, "SAME"),
        GlobalAveragePooling2D()
    ):

        batch_output = layer.forward(inputs)

        individual = np.concatenate([
            layer.forward(inputs[i:i + 1])
            for i in range(len(inputs))
        ], axis=0)

        np.testing.assert_allclose(
            batch_output,
            individual,
            atol=1e-6
        )

    print("Batch independence: passed")


# ==========================================
# TensorFlow verification
# ==========================================

def verify_tensorflow():

    import tensorflow as tf

    print("\n--- TensorFlow Verification ---")

    rng = np.random.default_rng(42)

    input_shapes = [
        (1, 49, 13, 1),
        (2, 10, 8, 3),
        (4, 11, 9, 8),
    ]

    pool_sizes = [
        (2, 2),
        (3, 3),
        (2, 3),
    ]

    strides = [
        (1, 1),
        (2, 2),
        (2, 1),
    ]

    maximum_reference_error = 0.0
    maximum_tf_error = 0.0

    total_cases = 0

    for shape in input_shapes:

        inputs = rng.normal(
            size=shape
        ).astype(np.float32)

        for pool_size in pool_sizes:

            for stride in strides:

                for padding in ("VALID", "SAME"):

                    for layer_class, tf_function in (
                        (
                            MaxPooling2D,
                            tf.nn.max_pool2d
                        ),
                        (
                            AveragePooling2D,
                            tf.nn.avg_pool2d
                        ),
                    ):

                        layer = layer_class(
                            pool_size,
                            stride,
                            padding
                        )

                        output = layer.forward(inputs)

                        reference = (
                            layer.forward_reference(
                                inputs
                            )
                        )

                        tf_output = tf_function(
                            inputs,
                            ksize=pool_size,
                            strides=stride,
                            padding=padding
                        ).numpy()

                        np.testing.assert_allclose(
                            output,
                            reference,
                            atol=1e-6,
                            rtol=1e-5
                        )

                        np.testing.assert_allclose(
                            output,
                            tf_output,
                            atol=1e-6,
                            rtol=1e-5
                        )

                        maximum_reference_error = max(
                            maximum_reference_error,
                            float(np.max(
                                np.abs(
                                    output - reference
                                )
                            ))
                        )

                        maximum_tf_error = max(
                            maximum_tf_error,
                            float(np.max(
                                np.abs(
                                    output - tf_output
                                )
                            ))
                        )

                        total_cases += 1

        # Global average pooling verification.

        gap = GlobalAveragePooling2D()

        output = gap.forward(inputs)

        reference = gap.forward_reference(inputs)

        tf_output = tf.reduce_mean(
            inputs,
            axis=(1, 2)
        ).numpy()

        np.testing.assert_allclose(
            output,
            reference,
            atol=1e-6
        )

        np.testing.assert_allclose(
            output,
            tf_output,
            atol=1e-6
        )

        maximum_reference_error = max(
            maximum_reference_error,
            float(np.max(
                np.abs(output - reference)
            ))
        )

        maximum_tf_error = max(
            maximum_tf_error,
            float(np.max(
                np.abs(output - tf_output)
            ))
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
# Resource analysis
# ==========================================

def resource_analysis():

    print("\n--- Resource Analysis ---")

    input_shape = (1, 49, 13, 8)

    input_elements = int(
        np.prod(input_shape[1:])
    )

    print("Input shape:", input_shape)
    print("Input elements:", input_elements)
    print("FP32 input memory:", input_elements * 4)

    for padding in ("VALID", "SAME"):

        for pool_size in (2, 3):

            for stride in (1, 2):

                layer = MaxPooling2D(
                    pool_size,
                    stride,
                    padding
                )

                shape = layer.output_shape(
                    input_shape
                )

                elements = int(
                    np.prod(shape[1:])
                )

                reduction = (
                    1 - elements / input_elements
                ) * 100

                # Nominal operation counts,
                # including full window positions.

                comparisons = (
                    elements * (pool_size ** 2 - 1)
                )

                additions = comparisons

                print(
                    f"\n{padding} "
                    f"pool={pool_size} "
                    f"stride={stride}"
                )

                print("Output shape:", shape)

                print(
                    "FP32 output memory:",
                    elements * 4,
                    "bytes"
                )

                print(
                    "INT8 output memory:",
                    elements,
                    "bytes"
                )

                print(
                    "Activation reduction:",
                    f"{reduction:.2f}%"
                )

                print(
                    "Nominal max comparisons:",
                    comparisons
                )

                print(
                    "Nominal average additions:",
                    additions
                )

                print(
                    "Average scaling operations:",
                    elements
                )

                print("Trainable parameters: 0")


# ==========================================
# Real MFCC experiment
# ==========================================

def mfcc_experiment():

    print("\n--- Real MFCC Pooling Experiment ---")

    samples = load_mfcc_samples()

    inputs = np.stack(
        list(samples.values()),
        axis=0
    )[:, :, :, None]

    rng = np.random.default_rng(42)

    conv = create_random_layer(
        1,
        8,
        rng,
        stride=1
    )

    features = conv.forward(inputs)

    max_pool = MaxPooling2D(
        2, 2, "SAME"
    )

    avg_pool = AveragePooling2D(
        2, 2, "SAME"
    )

    gap = GlobalAveragePooling2D()

    max_output = max_pool.forward(features)
    avg_output = avg_pool.forward(features)
    gap_output = gap.forward(features)

    print("MFCC input:", inputs.shape)
    print("Convolution output:", features.shape)
    print("Max pooling output:", max_output.shape)
    print("Average pooling output:", avg_output.shape)
    print("GAP output:", gap_output.shape)

    assert np.all(
        max_output >= avg_output - 1e-6
    )

    for i, name in enumerate(samples):

        print(f"\nClass: {name}")

        print(
            "Original activation mean:",
            np.mean(features[i])
        )

        print(
            "Max pooled mean:",
            np.mean(max_output[i])
        )

        print(
            "Average pooled mean:",
            np.mean(avg_output[i])
        )

        print(
            "Global average vector:",
            gap_output[i]
        )

    print("\nReal MFCC verification passed!")

    return (
        list(samples),
        features,
        max_output,
        avg_output,
        gap_output
    )


# ==========================================
# Classification head comparison
# ==========================================

def compare_classification_heads():

    print("\n--- Classification Head Comparison ---")

    H, W, C = 13, 4, 32
    classes = 3

    flattened = H * W * C

    flatten_weights = flattened * classes
    gap_weights = C * classes

    flatten_parameters = (
        flatten_weights + classes
    )

    gap_parameters = (
        gap_weights + classes
    )

    print("\nFlatten + Dense")

    print("Input elements:", flattened)
    print("Parameters:", flatten_parameters)
    print("Dense MACs:", flatten_weights)

    print(
        "FP32 parameter memory:",
        flatten_parameters * 4
    )

    print(
        "Quantized parameter memory:",
        flatten_weights + classes * 4
    )

    print("\nGAP + Dense")

    print("Input elements:", C)
    print("Parameters:", gap_parameters)
    print("Dense MACs:", gap_weights)

    print(
        "FP32 parameter memory:",
        gap_parameters * 4
    )

    print(
        "Quantized parameter memory:",
        gap_weights + classes * 4
    )

    print(
        "GAP additions:",
        C * (H * W - 1)
    )

    print("GAP averaging operations:", C)

    print(
        "\nParameter reduction:",
        f"{100 * (1 - gap_parameters / flatten_parameters):.2f}%"
    )

    assert flatten_parameters == 4995
    assert gap_parameters == 99


# ==========================================
# Performance benchmark
# ==========================================

def benchmark():

    print("\n--- Performance Benchmark ---")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(1, 49, 13, 8)
    ).astype(np.float32)

    layers = {
        "Max pooling": MaxPooling2D(
            2, 2, "SAME"
        ),

        "Average pooling": AveragePooling2D(
            2, 2, "SAME"
        ),

        "Global average pooling":
            GlobalAveragePooling2D(),
    }

    for name, layer in layers.items():

        reference = layer.forward_reference(
            inputs
        )

        optimized = layer.forward(inputs)

        np.testing.assert_allclose(
            reference,
            optimized,
            atol=1e-6,
            rtol=1e-5
        )

        print(f"\n{name}")

        timings_by_method = {}

        for method, function in (
            ("Reference", layer.forward_reference),
            ("Vectorized", layer.forward),
        ):

            for _ in range(5):
                function(inputs)

            timings = []

            for _ in range(100):

                start = time.perf_counter_ns()

                function(inputs)

                end = time.perf_counter_ns()

                timings.append(
                    (end - start) / 1000
                )

            median = float(np.median(timings))

            timings_by_method[method] = median

            print(
                f"  {method:<12}"
                f"Median: {median:9.3f} us  "
                f"P95: {np.percentile(timings, 95):9.3f} us"
            )

        print(
            "  Speedup:",
            f"{timings_by_method['Reference'] / timings_by_method['Vectorized']:.2f}x"
        )


# ==========================================
# Visualization
# ==========================================

def plot_results(
    names,
    features,
    max_output,
    avg_output,
    gap_output
):

    output_dir = (
        RESULTS_DIR / "cnn_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(16, 10),
        constrained_layout=True
    )

    # Select one channel for spatial comparison.

    channel = 0

    limit = max(
        float(np.max(features[:, :, :, channel])),
        1e-8
    )

    for row, name in enumerate(names):

        for col, (title, values) in enumerate([
            ("Original", features),
            ("Max pooling", max_output),
            ("Average pooling", avg_output),
        ]):

            image = axes[row, col].imshow(
                values[row, :, :, channel].T,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="viridis",
                vmin=0,
                vmax=limit
            )

            axes[row, col].set_title(
                f"{title}\n"
                f"{values.shape[1:3]}"
            )

            axes[row, col].set_xlabel(
                "Time position"
            )

            if col == 0:
                axes[row, col].set_ylabel(name)

        axes[row, 3].bar(
            np.arange(gap_output.shape[-1]),
            gap_output[row]
        )

        axes[row, 3].set_title(
            "Global average pooling"
        )

        axes[row, 3].set_xlabel("Channel")

        axes[row, 3].set_ylim(
            0,
            max(float(np.max(gap_output)), 1e-8)
            * 1.1
        )

    fig.colorbar(
        image,
        ax=axes[:, :3],
        shrink=0.7
    )

    fig.suptitle(
        "Pooling Operations on CNN Feature Maps"
    )

    path = output_dir / "pooling_feature_maps.png"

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

    print("Pooling Operations Experiment")
    print("=============================")

    verify_manual()

    verify_special_cases()

    verify_tensorflow()

    resource_analysis()

    results = mfcc_experiment()

    compare_classification_heads()

    benchmark()

    print("\nAll pooling tests passed!")

    plot_results(*results)


if __name__ == "__main__":
    main()