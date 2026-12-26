import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from scripts.project_paths import RESULTS_DIR

from scripts.experiments.convolutional_networks.padding_stride import (
    calculate_geometry,
    normalize_stride,
    convolution_strided,
)

from scripts.experiments.convolutional_networks.convolution import (
    load_mfcc_samples,
    create_kernels,
)

from scripts.experiments.neural_networks.activation_functions import (
    relu,
)


# ==========================================
# Conv2D layer
# ==========================================

class Conv2D:

    def __init__(
        self,
        weights,
        biases,
        stride=1,
        padding="VALID",
        activation=None
    ):

        self.weights = np.asarray(
            weights,
            dtype=np.float32
        )

        self.biases = np.asarray(
            biases,
            dtype=np.float32
        )

        if self.weights.ndim != 4:
            raise ValueError(
                "Expected HWIO kernel tensor"
            )

        (
            self.kernel_height,
            self.kernel_width,
            self.input_channels,
            self.output_channels
        ) = self.weights.shape

        if min(self.weights.shape) <= 0:
            raise ValueError(
                "Invalid kernel dimensions"
            )

        if self.biases.shape != (
            self.output_channels,
        ):
            raise ValueError(
                "Invalid bias dimensions"
            )

        if not np.all(np.isfinite(self.weights)):
            raise ValueError("Invalid weights")

        if not np.all(np.isfinite(self.biases)):
            raise ValueError("Invalid biases")

        self.stride = normalize_stride(stride)

        self.padding = padding.upper()

        if self.padding not in ("VALID", "SAME"):
            raise ValueError("Invalid padding")

        self.activation = activation

    @property
    def num_parameters(self):

        return (
            self.weights.size
            + self.biases.size
        )

    @property
    def parameter_memory(self):

        return (
            self.weights.nbytes
            + self.biases.nbytes
        )

    @property
    def quantized_parameter_memory(self):

        return (
            self.weights.size
            + self.biases.size * 4
        )

    def output_shape(self, input_shape):

        if len(input_shape) != 4:
            raise ValueError("Expected NHWC shape")

        N, H, W, C = input_shape

        if C != self.input_channels:
            raise ValueError(
                "Input channel mismatch"
            )

        spatial_shape, _ = calculate_geometry(
            (H, W),
            (
                self.kernel_height,
                self.kernel_width
            ),
            self.stride,
            self.padding
        )

        OH, OW = spatial_shape

        return (
            N,
            OH,
            OW,
            self.output_channels
        )

    def macs_per_sample(self, input_shape):

        _, OH, OW, _ = self.output_shape(
            input_shape
        )

        return OH * OW * self.weights.size

    def prepare_inputs(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.ndim != 4:
            raise ValueError(
                "Expected NHWC input tensor"
            )

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Invalid input values")

        expected_shape = self.output_shape(
            inputs.shape
        )

        _, H, W, _ = inputs.shape

        _, pad = calculate_geometry(
            (H, W),
            (
                self.kernel_height,
                self.kernel_width
            ),
            self.stride,
            self.padding
        )

        if any(p for axis in pad for p in axis):

            inputs = np.pad(
                inputs,
                (
                    (0, 0),
                    pad[0],
                    pad[1],
                    (0, 0)
                ),
                mode="constant"
            )

        return inputs, expected_shape

    def forward(self, inputs):

        padded, expected_shape = (
            self.prepare_inputs(inputs)
        )

        sh, sw = self.stride

        # Shape:
        # (N, OH_full, OW_full, Cin, KH, KW)

        windows = sliding_window_view(
            padded,
            (
                self.kernel_height,
                self.kernel_width
            ),
            axis=(1, 2)
        )

        # Apply spatial stride.

        windows = windows[
            :, ::sh, ::sw, :, :, :
        ]

        # Sum over KH, KW and Cin.
        #
        # windows: N, H, W, C, KH, KW
        # weights: KH, KW, C, F
        # output:  N, H, W, F

        output = np.einsum(
            "nhwcij,ijcf->nhwf",
            windows,
            self.weights
        )

        output = output + self.biases

        if output.shape != expected_shape:
            raise RuntimeError(
                "Unexpected output shape"
            )

        if self.activation is not None:

            output = self.activation(output)

        return output

    def forward_reference(self, inputs):

        padded, expected_shape = (
            self.prepare_inputs(inputs)
        )

        N, OH, OW, F = expected_shape

        sh, sw = self.stride

        output = np.empty(
            expected_shape,
            dtype=np.float32
        )

        for n in range(N):

            for i in range(OH):

                for j in range(OW):

                    row = i * sh
                    col = j * sw

                    patch = padded[
                        n,
                        row:row + self.kernel_height,
                        col:col + self.kernel_width,
                        :
                    ]

                    for f in range(F):

                        products = (
                            patch
                            * self.weights[:, :, :, f]
                        )

                        output[n, i, j, f] = (
                            np.sum(
                                products,
                                dtype=np.float32
                            )
                            + self.biases[f]
                        )

        if self.activation is not None:

            output = self.activation(output)

        return output


# ==========================================
# Manual numerical verification
# ==========================================

def verify_manual_case():

    print("\n--- Manual Numerical Verification ---")

    # One sample, 2x2 spatial dimensions,
    # two input channels.

    inputs = np.array([
        [
            [[1, 2], [2, 1]],
            [[0, 4], [3, 0]]
        ]
    ], dtype=np.float32)

    # Two independent 2x2x2 filters.

    weights = np.zeros(
        (2, 2, 2, 2),
        dtype=np.float32
    )

    # Filter 0 sums both channels.

    weights[:, :, :, 0] = 1.0

    # Filter 1 subtracts channel 1
    # from channel 0.

    weights[:, :, 0, 1] = 1.0
    weights[:, :, 1, 1] = -1.0

    biases = np.array(
        [0.5, -0.5],
        dtype=np.float32
    )

    layer = Conv2D(
        weights,
        biases
    )

    reference = layer.forward_reference(
        inputs
    )

    output = layer.forward(inputs)

    expected = np.array(
        [[[[13.5, -1.5]]]],
        dtype=np.float32
    )

    print("Input shape:", inputs.shape)
    print("Kernel shape:", weights.shape)
    print("Bias shape:", biases.shape)

    print("\nInput channel 0:")
    print(inputs[0, :, :, 0])

    print("\nInput channel 1:")
    print(inputs[0, :, :, 1])

    print("\nExpected output:", expected)
    print("Reference output:", reference)
    print("Vectorized output:", output)

    np.testing.assert_allclose(
        output,
        expected,
        atol=1e-6
    )

    np.testing.assert_allclose(
        output,
        reference,
        atol=1e-6
    )

    print("\nParameters:", layer.num_parameters)

    print(
        "MACs:",
        layer.macs_per_sample(inputs.shape)
    )

    print("Manual verification passed!")


# ==========================================
# Backward compatibility
# ==========================================

def verify_single_channel():

    print("\n--- Single-Channel Compatibility ---")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(49, 13)
    ).astype(np.float32)

    kernel = rng.normal(
        size=(3, 3)
    ).astype(np.float32)

    bias = np.float32(0.25)

    maximum_error = 0.0

    for padding in ("VALID", "SAME"):

        for stride in (
            (1, 1),
            (2, 2),
            (2, 1),
            (1, 2)
        ):

            layer = Conv2D(
                kernel[:, :, None, None],
                [bias],
                stride=stride,
                padding=padding
            )

            output = layer.forward(
                inputs[None, :, :, None]
            )[0, :, :, 0]

            expected = convolution_strided(
                inputs,
                kernel,
                stride=stride,
                padding=padding,
                bias=bias
            )

            np.testing.assert_allclose(
                output,
                expected,
                atol=1e-5,
                rtol=1e-5
            )

            error = float(
                np.max(
                    np.abs(output - expected)
                )
            )

            maximum_error = max(
                maximum_error,
                error
            )

    print("Test cases: 8")
    print("Maximum difference:", maximum_error)

    print("Single-channel compatibility passed!")


# ==========================================
# Batch independence
# ==========================================

def verify_batch_processing():

    print("\n--- Batch Processing Verification ---")

    rng = np.random.default_rng(42)

    inputs = rng.normal(
        size=(8, 15, 9, 4)
    ).astype(np.float32)

    weights = rng.normal(
        size=(3, 3, 4, 8)
    ).astype(np.float32)

    biases = rng.normal(
        size=8
    ).astype(np.float32)

    layer = Conv2D(
        weights,
        biases,
        stride=2,
        padding="SAME",
        activation=relu
    )

    batch_output = layer.forward(inputs)

    individual_outputs = np.concatenate([
        layer.forward(inputs[i:i + 1])
        for i in range(len(inputs))
    ], axis=0)

    np.testing.assert_allclose(
        batch_output,
        individual_outputs,
        atol=1e-5,
        rtol=1e-5
    )

    print("Input shape:", inputs.shape)
    print("Output shape:", batch_output.shape)

    print(
        "Maximum difference:",
        np.max(
            np.abs(
                batch_output
                - individual_outputs
            )
        )
    )

    print("Batch processing passed!")


# ==========================================
# TensorFlow reference verification
# ==========================================

def verify_tensorflow():

    import tensorflow as tf

    print("\n--- TensorFlow Verification ---")

    rng = np.random.default_rng(42)

    input_shapes = [
        (1, 49, 13, 1),
        (2, 10, 8, 3),
        (4, 11, 9, 4),
    ]

    kernel_shapes = [
        (1, 1),
        (2, 2),
        (3, 3),
        (3, 5),
    ]

    output_channels = [1, 4, 8]

    strides = [
        (1, 1),
        (2, 2),
        (2, 1),
    ]

    total_cases = 0

    maximum_reference_error = 0.0
    maximum_tf_error = 0.0

    for input_shape in input_shapes:

        inputs = rng.normal(
            size=input_shape
        ).astype(np.float32)

        cin = input_shape[-1]

        for kh, kw in kernel_shapes:

            for cout in output_channels:

                weights = rng.normal(
                    0.0,
                    0.2,
                    size=(kh, kw, cin, cout)
                ).astype(np.float32)

                biases = rng.normal(
                    0.0,
                    0.1,
                    size=cout
                ).astype(np.float32)

                for stride in strides:

                    sh, sw = stride

                    for padding in (
                        "VALID",
                        "SAME"
                    ):

                        for activation in (
                            None,
                            relu
                        ):

                            layer = Conv2D(
                                weights,
                                biases,
                                stride=stride,
                                padding=padding,
                                activation=activation
                            )

                            output = layer.forward(
                                inputs
                            )

                            reference = (
                                layer.forward_reference(
                                    inputs
                                )
                            )

                            tf_output = tf.nn.conv2d(
                                inputs,
                                weights,
                                strides=[1, sh, sw, 1],
                                padding=padding
                            )

                            tf_output = tf.nn.bias_add(
                                tf_output,
                                biases
                            )

                            if activation is not None:

                                tf_output = tf.nn.relu(
                                    tf_output
                                )

                            tf_output = tf_output.numpy()

                            np.testing.assert_allclose(
                                output,
                                reference,
                                atol=1e-5,
                                rtol=1e-5
                            )

                            np.testing.assert_allclose(
                                output,
                                tf_output,
                                atol=1e-5,
                                rtol=1e-5
                            )

                            ref_error = float(
                                np.max(
                                    np.abs(
                                        output - reference
                                    )
                                )
                            )

                            tf_error = float(
                                np.max(
                                    np.abs(
                                        output - tf_output
                                    )
                                )
                            )

                            maximum_reference_error = max(
                                maximum_reference_error,
                                ref_error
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
# Multiple-filter MFCC experiment
# ==========================================

def mfcc_filter_experiment(samples):

    print("\n--- Multiple-Filter MFCC Experiment ---")

    kernels = create_kernels()

    # Each kernel has shape (3, 3).
    #
    # Combined tensor:
    # (3, 3, 1, 4)

    weights = np.stack(
        list(kernels.values()),
        axis=-1
    )[:, :, None, :]

    biases = np.zeros(
        len(kernels),
        dtype=np.float32
    )

    layer = Conv2D(
        weights,
        biases,
        padding="SAME"
    )

    # Stack all three classes into one batch.

    inputs = np.stack(
        list(samples.values()),
        axis=0
    )[:, :, :, None]

    outputs = layer.forward(inputs)

    print("Input shape:", inputs.shape)
    print("Kernel shape:", weights.shape)
    print("Output shape:", outputs.shape)

    print("\nParameters:", layer.num_parameters)

    print(
        "MACs per sample:",
        layer.macs_per_sample(inputs.shape)
    )

    print(
        "Parameter memory:",
        layer.parameter_memory,
        "bytes"
    )

    for n, name in enumerate(samples):

        print(f"\nClass: {name}")

        for f, kernel_name in enumerate(kernels):

            expected = convolution_strided(
                inputs[n, :, :, 0],
                kernels[kernel_name],
                padding="SAME"
            )

            output = outputs[n, :, :, f]

            np.testing.assert_allclose(
                output,
                expected,
                atol=1e-5,
                rtol=1e-5
            )

            print(
                f"  {kernel_name:<24}"
                f"std={np.std(output):.6f}"
            )

    print("\nIndependent filter verification passed!")

    return inputs, outputs, list(kernels)


# ==========================================
# Random convolution layer factory
# ==========================================

def create_random_layer(
    cin,
    cout,
    rng,
    stride=1,
    padding="SAME",
    activation=relu
):

    kh = kw = 3

    fan_in = kh * kw * cin

    weights = rng.normal(
        0.0,
        np.sqrt(2.0 / fan_in),
        size=(kh, kw, cin, cout)
    ).astype(np.float32)

    biases = np.zeros(
        cout,
        dtype=np.float32
    )

    return Conv2D(
        weights,
        biases,
        stride=stride,
        padding=padding,
        activation=activation
    )


# ==========================================
# Multi-layer convolution experiment
# ==========================================

def multilayer_experiment(inputs):

    print("\n--- Multi-Layer Convolution Experiment ---")

    rng = np.random.default_rng(42)

    layers = [
        create_random_layer(
            1, 8, rng,
            stride=1
        ),

        create_random_layer(
            8, 16, rng,
            stride=2
        ),

        create_random_layer(
            16, 32, rng,
            stride=2
        ),
    ]

    output = inputs

    total_parameters = 0
    total_macs = 0
    total_memory = 0

    activations = []

    for i, layer in enumerate(layers):

        input_shape = output.shape

        output = layer.forward(output)

        activations.append(output)

        macs = layer.macs_per_sample(
            input_shape
        )

        total_parameters += layer.num_parameters
        total_macs += macs
        total_memory += layer.parameter_memory

        print(f"\nConvolution layer {i + 1}")

        print("Input shape:", input_shape)
        print("Kernel shape:", layer.weights.shape)
        print("Output shape:", output.shape)

        print(
            "Parameters:",
            layer.num_parameters
        )

        print("MACs per sample:", macs)

        print(
            "FP32 parameter memory:",
            layer.parameter_memory,
            "bytes"
        )

        print(
            "FP32 output memory per sample:",
            output[0].nbytes,
            "bytes"
        )

        print(
            "Zero activation percentage:",
            f"{100 * np.mean(output == 0):.2f}%"
        )

        assert np.all(np.isfinite(output))
        assert np.all(output >= 0)

    print("\nTotal parameters:", total_parameters)

    print("Total MACs per sample:", total_macs)

    print(
        "Total FP32 parameter memory:",
        total_memory,
        "bytes"
    )

    print(
        "Estimated quantized parameter memory:",
        sum(
            layer.quantized_parameter_memory
            for layer in layers
        ),
        "bytes"
    )

    assert total_parameters == 5888
    assert total_macs == 487080

    print("Multi-layer verification passed!")

    return layers, activations


# ==========================================
# Performance benchmarking
# ==========================================

def benchmark():

    print("\n--- Performance Benchmark ---")

    rng = np.random.default_rng(42)

    layer = create_random_layer(
        8,
        16,
        rng,
        stride=2
    )

    inputs = rng.normal(
        size=(1, 49, 13, 8)
    ).astype(np.float32)

    reference = layer.forward_reference(
        inputs
    )

    optimized = layer.forward(inputs)

    np.testing.assert_allclose(
        optimized,
        reference,
        atol=1e-5,
        rtol=1e-5
    )

    functions = {
        "Reference": layer.forward_reference,
        "Vectorized": layer.forward,
    }

    results = {}

    for name, function in functions.items():

        for _ in range(3):
            function(inputs)

        timings = []

        for _ in range(50):

            start = time.perf_counter_ns()

            function(inputs)

            end = time.perf_counter_ns()

            timings.append(
                (end - start) / 1000
            )

        median = float(np.median(timings))

        results[name] = median

        print(f"\n{name}")

        print(f"Median: {median:.3f} us")

        print(
            f"P95: "
            f"{np.percentile(timings, 95):.3f} us"
        )

    print(
        "\nSpeedup:",
        f"{results['Reference'] / results['Vectorized']:.2f}x"
    )

    print("\n--- Batch Benchmark ---")

    for batch_size in (1, 8, 32):

        batch = rng.normal(
            size=(batch_size, 49, 13, 8)
        ).astype(np.float32)

        for _ in range(5):
            layer.forward(batch)

        timings = []

        for _ in range(100):

            start = time.perf_counter_ns()

            layer.forward(batch)

            end = time.perf_counter_ns()

            timings.append(
                (end - start) / 1000
            )

        median = float(np.median(timings))

        print(f"\nBatch size: {batch_size}")

        print(f"Median latency: {median:.3f} us")

        print(
            "Amortized latency per sample:",
            f"{median / batch_size:.3f} us"
        )

        print(
            "Throughput:",
            f"{batch_size * 1e6 / median:.2f} samples/s"
        )


# ==========================================
# Feature map visualization
# ==========================================

def plot_feature_maps(
    samples,
    inputs,
    outputs,
    kernel_names,
    activations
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
        5,
        figsize=(17, 10),
        constrained_layout=True
    )

    for col in range(5):

        if col == 0:

            values = inputs[:, :, :, 0]

            title = "Original MFCC"

        else:

            values = outputs[:, :, :, col - 1]

            title = kernel_names[col - 1]

        limit = max(
            float(np.max(np.abs(values))),
            1e-8
        )

        for row, name in enumerate(samples):

            image = axes[row, col].imshow(
                values[row].T,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit
            )

            if row == 0:
                axes[row, col].set_title(title)

            if col == 0:
                axes[row, col].set_ylabel(name)

            axes[row, col].set_xlabel(
                "Time position"
            )

        fig.colorbar(
            image,
            ax=axes[:, col],
            shrink=0.7
        )

    fig.suptitle(
        "Multiple Filters on MFCC Inputs"
    )

    path = (
        output_dir / "multiple_filters.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("\nSaved:", path)

    # Visualize the first eight channels
    # of each successive convolution layer.

    fig, axes = plt.subplots(
        3,
        8,
        figsize=(18, 9),
        constrained_layout=True
    )

    for row, output in enumerate(activations):

        values = output[0, :, :, :8]

        limit = max(
            float(np.max(values)),
            1e-8
        )

        for col in range(8):

            image = axes[row, col].imshow(
                values[:, :, col].T,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="viridis",
                vmin=0,
                vmax=limit
            )

            if row == 0:

                axes[row, col].set_title(
                    f"Channel {col + 1}"
                )

            if col == 0:

                axes[row, col].set_ylabel(
                    f"Conv {row + 1}\n"
                    f"{output.shape[1:]}"
                )

        fig.colorbar(
            image,
            ax=axes[row, :],
            shrink=0.7
        )

    fig.suptitle(
        "Multi-Layer CNN Feature Maps "
        "(Untrained Filters)"
    )

    path = (
        output_dir / "multilayer_feature_maps.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)

    plt.show()


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Multi-Channel Convolution Experiment")
    print("====================================")

    verify_manual_case()

    verify_single_channel()

    verify_batch_processing()

    verify_tensorflow()

    samples = load_mfcc_samples()

    inputs, outputs, kernel_names = (
        mfcc_filter_experiment(samples)
    )

    layers, activations = (
        multilayer_experiment(inputs)
    )

    benchmark()

    print("\nAll Conv2D tests passed!")

    plot_feature_maps(
        samples,
        inputs,
        outputs,
        kernel_names,
        activations
    )


if __name__ == "__main__":
    main()