
import json
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib.pyplot as plt

from scripts.project_paths import RESULTS_DIR

from scripts.experiments.convolutional_networks.receptive_field import (
    create_architectures,
    analyze_receptive_field,
    audio_coverage,
)


INPUT_SHAPE = (49, 13, 1)
NUM_CLASSES = 3


# ==========================================
# Layer resource information
# ==========================================

@dataclass
class LayerCost:

    name: str
    input_shape: tuple
    output_shape: tuple

    weights: int = 0
    biases: int = 0
    macs: int = 0

    additions: int = 0
    comparisons: int = 0
    scaling_operations: int = 0

    @property
    def parameters(self):
        return self.weights + self.biases

    @property
    def fp32_parameter_bytes(self):
        return self.parameters * 4

    @property
    def int8_parameter_bytes(self):
        return self.weights + self.biases * 4

    @property
    def input_elements(self):
        return int(np.prod(self.input_shape))

    @property
    def output_elements(self):
        return int(np.prod(self.output_shape))

    @property
    def fp32_activation_bytes(self):
        return self.output_elements * 4

    @property
    def int8_activation_bytes(self):
        return self.output_elements

    @property
    def live_elements(self):
        return self.input_elements + self.output_elements

    def to_dict(self):

        result = asdict(self)

        result.update({
            "parameters": self.parameters,
            "fp32_parameter_bytes":
                self.fp32_parameter_bytes,
            "int8_parameter_bytes":
                self.int8_parameter_bytes,
            "input_elements": self.input_elements,
            "output_elements": self.output_elements,
            "fp32_activation_bytes":
                self.fp32_activation_bytes,
            "int8_activation_bytes":
                self.int8_activation_bytes,
            "live_elements": self.live_elements,
        })

        return result


# ==========================================
# Convolution resource calculation
# ==========================================

def convolution_cost(
    name,
    input_shape,
    output_shape,
    kernel
):

    _, _, ci = input_shape
    oh, ow, co = output_shape

    kh, kw = kernel

    weights = kh * kw * ci * co
    biases = co

    macs = oh * ow * weights

    return LayerCost(
        name=name,
        input_shape=input_shape,
        output_shape=output_shape,
        weights=weights,
        biases=biases,
        macs=macs,

        # Bias addition per output element.
        additions=oh * ow * co,

        # ReLU comparison per output element.
        comparisons=oh * ow * co,
    )


# ==========================================
# Max pooling resource calculation
# ==========================================

def pooling_cost(
    name,
    input_shape,
    output_shape,
    kernel
):

    kh, kw = kernel

    elements = int(np.prod(output_shape))

    return LayerCost(
        name=name,
        input_shape=input_shape,
        output_shape=output_shape,

        # Nominal full-window comparisons.
        comparisons=elements * (kh * kw - 1),
    )


# ==========================================
# Global average pooling
# ==========================================

def gap_cost(input_shape):

    h, w, c = input_shape

    return LayerCost(
        name="GAP",
        input_shape=input_shape,
        output_shape=(c,),
        additions=c * (h * w - 1),
        scaling_operations=c,
    )


# ==========================================
# Dense layer resource calculation
# ==========================================

def dense_cost(
    name,
    input_shape,
    output_size,
    relu=False
):

    input_size = int(np.prod(input_shape))

    weights = input_size * output_size

    return LayerCost(
        name=name,
        input_shape=input_shape,
        output_shape=(output_size,),
        weights=weights,
        biases=output_size,
        macs=weights,
        additions=output_size,
        comparisons=output_size if relu else 0,
    )


# ==========================================
# CNN architecture profiler
# ==========================================

def profile_cnn(
    layers,
    channels,
    input_shape=INPUT_SHAPE,
    head="gap"
):

    geometry = analyze_receptive_field(
        layers,
        input_shape[:2]
    )

    costs = []

    current_shape = tuple(
        map(int, input_shape)
    )

    conv_index = 0

    for index, layer in enumerate(layers):

        oh, ow = map(
            int,
            geometry[index + 1]["shape"]
        )

        if layer.name.startswith("Pool"):

            output_shape = (
                oh,
                ow,
                current_shape[-1]
            )

            cost = pooling_cost(
                layer.name,
                current_shape,
                output_shape,
                layer.kernel
            )

        else:

            co = channels[conv_index]

            output_shape = (oh, ow, co)

            cost = convolution_cost(
                layer.name,
                current_shape,
                output_shape,
                layer.kernel
            )

            conv_index += 1

        costs.append(cost)

        current_shape = output_shape

    if conv_index != len(channels):
        raise ValueError("Channel configuration mismatch")

    if head == "gap":

        cost = gap_cost(current_shape)

        costs.append(cost)

        current_shape = cost.output_shape

    elif head == "flatten":

        # Flatten is treated as a view.
        # No additional activation allocation.

        pass

    else:

        raise ValueError("Invalid classification head")

    costs.append(
        dense_cost(
            "Dense",
            current_shape,
            NUM_CLASSES
        )
    )

    summary = summarize(costs)

    final_geometry = geometry[-1]

    summary.update({
        "receptive_field": tuple(
            map(int, final_geometry["rf"])
        ),

        "effective_stride": tuple(
            map(int, final_geometry["jump"])
        ),

        "audio_coverage_ms": int(
            audio_coverage(
                final_geometry["rf"][0]
            )
        ),

        "head": head,
        "channels": list(channels),
    })

    return costs, summary


# ==========================================
# MLP baseline profiler
# ==========================================

def profile_mlp():

    dimensions = [637, 32, 16, 3]

    costs = []

    for i in range(len(dimensions) - 1):

        costs.append(
            dense_cost(
                f"Dense {i + 1}",
                (dimensions[i],),
                dimensions[i + 1],
                relu=i < len(dimensions) - 2
            )
        )

    return costs, summarize(costs)


# ==========================================
# Aggregate resource requirements
# ==========================================

def summarize(costs):

    if not costs:
        raise ValueError("Empty architecture")

    peak_layer = max(
        costs,
        key=lambda layer: layer.live_elements
    )

    mac_bottleneck = max(
        costs,
        key=lambda layer: layer.macs
    )

    parameter_bottleneck = max(
        costs,
        key=lambda layer: layer.parameters
    )

    all_activation_elements = (
        costs[0].input_elements
        + sum(
            layer.output_elements
            for layer in costs
        )
    )

    return {

        "parameters": sum(
            layer.parameters for layer in costs
        ),

        "weights": sum(
            layer.weights for layer in costs
        ),

        "biases": sum(
            layer.biases for layer in costs
        ),

        "macs": sum(
            layer.macs for layer in costs
        ),

        "additional_additions": sum(
            layer.additions for layer in costs
        ),

        "comparisons": sum(
            layer.comparisons for layer in costs
        ),

        "scaling_operations": sum(
            layer.scaling_operations
            for layer in costs
        ),

        "fp32_parameter_bytes": sum(
            layer.fp32_parameter_bytes
            for layer in costs
        ),

        "int8_parameter_bytes": sum(
            layer.int8_parameter_bytes
            for layer in costs
        ),

        "fp32_all_activation_bytes":
            all_activation_elements * 4,

        "int8_all_activation_bytes":
            all_activation_elements,

        "fp32_peak_activation_bytes":
            peak_layer.live_elements * 4,

        "int8_peak_activation_bytes":
            peak_layer.live_elements,

        "peak_activation_layer":
            peak_layer.name,

        "mac_bottleneck":
            mac_bottleneck.name,

        "parameter_bottleneck":
            parameter_bottleneck.name,
    }


# ==========================================
# Manual numerical verification
# ==========================================

def verify_manual(architectures):

    print("\n--- Manual Verification ---")

    cost = convolution_cost(
        "Example",
        (5, 5, 2),
        (3, 3, 4),
        (3, 3)
    )

    assert cost.weights == 72
    assert cost.biases == 4
    assert cost.parameters == 76
    assert cost.macs == 648
    assert cost.fp32_parameter_bytes == 304
    assert cost.int8_parameter_bytes == 88

    print("Convolution calculation: passed")

    _, mlp = profile_mlp()

    assert mlp["parameters"] == 20995
    assert mlp["macs"] == 20944
    assert mlp["fp32_parameter_bytes"] == 83980
    assert mlp["int8_parameter_bytes"] == 21148
    assert mlp["fp32_peak_activation_bytes"] == 2676

    print("MLP baseline: passed")

    _, cnn = profile_cnn(
        architectures["Strided CNN"],
        [8, 16, 32]
    )

    assert cnn["parameters"] == 5987
    assert cnn["macs"] == 487176
    assert cnn["fp32_parameter_bytes"] == 23948
    assert cnn["int8_parameter_bytes"] == 6164
    assert cnn["fp32_peak_activation_bytes"] == 31584
    assert cnn["int8_peak_activation_bytes"] == 7896

    print("Strided CNN + GAP: passed")

    _, flatten = profile_cnn(
        architectures["Strided CNN"],
        [8, 16, 32],
        head="flatten"
    )

    assert flatten["parameters"] == 10883
    assert flatten["macs"] == 492072

    print("Strided CNN + Flatten: passed")

    print("Manual verification passed!")


# ==========================================
# Independent Keras verification
# ==========================================

def verify_keras(
    layers,
    channels,
    costs,
    summary,
    head="gap"
):

    import tensorflow as tf

    inputs = tf.keras.Input(
        shape=INPUT_SHAPE
    )

    x = inputs

    conv_index = 0
    keras_layers = []

    for layer in layers:

        if layer.name.startswith("Pool"):

            operation = tf.keras.layers.MaxPooling2D(
                pool_size=layer.kernel,
                strides=layer.stride,
                padding=layer.padding.lower()
            )

        else:

            operation = tf.keras.layers.Conv2D(
                filters=channels[conv_index],
                kernel_size=layer.kernel,
                strides=layer.stride,
                dilation_rate=layer.dilation,
                padding=layer.padding.lower(),
                activation="relu",
                use_bias=True
            )

            conv_index += 1

        x = operation(x)

        keras_layers.append(operation)

    if head == "gap":

        operation = (
            tf.keras.layers.GlobalAveragePooling2D()
        )

        x = operation(x)

        keras_layers.append(operation)

    else:

        x = tf.keras.layers.Flatten()(x)

    operation = tf.keras.layers.Dense(
        NUM_CLASSES
    )

    x = operation(x)

    keras_layers.append(operation)

    model = tf.keras.Model(inputs, x)

    assert model.count_params() == summary["parameters"]

    assert len(keras_layers) == len(costs)

    keras_macs = 0

    for operation, cost in zip(
        keras_layers,
        costs
    ):

        actual_shape = tuple(
            int(v) for v in operation.output.shape[1:]
        )

        assert actual_shape == cost.output_shape

        assert operation.count_params() == cost.parameters

        if isinstance(
            operation,
            tf.keras.layers.Conv2D
        ):

            kernel_weights = int(
                np.prod(operation.kernel.shape)
            )

            oh, ow, _ = actual_shape

            keras_macs += (
                kernel_weights * oh * ow
            )

        elif isinstance(
            operation,
            tf.keras.layers.Dense
        ):

            keras_macs += int(
                np.prod(operation.kernel.shape)
            )

    assert keras_macs == summary["macs"]

    return model


# ==========================================
# Detailed layer report
# ==========================================

def print_layer_report(costs, summary):

    print(
        f"{'Layer':<12}"
        f"{'Output':<18}"
        f"{'Params':>10}"
        f"{'MACs':>12}"
        f"{'FP32 B':>12}"
        f"{'INT8 B':>10}"
    )

    print("-" * 74)

    for layer in costs:

        print(
            f"{layer.name:<12}"
            f"{str(layer.output_shape):<18}"
            f"{layer.parameters:>10,}"
            f"{layer.macs:>12,}"
            f"{layer.fp32_activation_bytes:>12,}"
            f"{layer.int8_activation_bytes:>10,}"
        )

    print("-" * 74)

    print(
        "Total parameters:",
        f"{summary['parameters']:,}"
    )

    print(
        "Total MACs:",
        f"{summary['macs']:,}"
    )

    print(
        "Additional additions:",
        summary["additional_additions"]
    )

    print(
        "Comparisons:",
        summary["comparisons"]
    )

    print(
        "Scaling operations:",
        summary["scaling_operations"]
    )

    print(
        "FP32 parameter memory:",
        summary["fp32_parameter_bytes"],
        "bytes"
    )

    print(
        "INT8 parameter memory:",
        summary["int8_parameter_bytes"],
        "bytes"
    )

    print(
        "FP32 peak live activations:",
        summary["fp32_peak_activation_bytes"],
        "bytes"
    )

    print(
        "INT8 peak live activations:",
        summary["int8_peak_activation_bytes"],
        "bytes"
    )

    print(
        "Peak activation layer:",
        summary["peak_activation_layer"]
    )

    print(
        "MAC bottleneck:",
        summary["mac_bottleneck"]
    )

    print(
        "Parameter bottleneck:",
        summary["parameter_bottleneck"]
    )


# ==========================================
# Architecture comparison
# ==========================================

def compare_architectures(architectures):

    print("\n--- Architecture Comparison ---")

    results = {}

    for name, layers in architectures.items():

        # Keep the first three channel counts
        # identical for a fair comparison.

        channels = (
            [8, 16, 32, 32]
            if name == "Deeper CNN"
            else [8, 16, 32]
        )

        costs, summary = profile_cnn(
            layers,
            channels
        )

        verify_keras(
            layers,
            channels,
            costs,
            summary
        )

        results[name] = {
            "layers": [
                layer.to_dict()
                for layer in costs
            ],
            "summary": summary
        }

        print(f"\n{name}")

        print_layer_report(costs, summary)

        print(
            "Receptive field:",
            summary["receptive_field"]
        )

        print(
            "Audio coverage:",
            summary["audio_coverage_ms"],
            "ms"
        )

        print("Keras verification passed!")

    # Compare classification heads.

    costs, summary = profile_cnn(
        architectures["Strided CNN"],
        [8, 16, 32],
        head="flatten"
    )

    verify_keras(
        architectures["Strided CNN"],
        [8, 16, 32],
        costs,
        summary,
        head="flatten"
    )

    results["Strided + Flatten"] = {
        "layers": [
            layer.to_dict()
            for layer in costs
        ],
        "summary": summary
    }

    costs, summary = profile_mlp()

    results["MLP"] = {
        "layers": [
            layer.to_dict()
            for layer in costs
        ],
        "summary": summary
    }

    return results


# ==========================================
# Summary table
# ==========================================

def print_comparison(results):

    print("\n--- Overall Resource Comparison ---")

    print(
        f"{'Architecture':<23}"
        f"{'Params':>10}"
        f"{'MACs':>14}"
        f"{'INT8 P(KiB)':>15}"
        f"{'INT8 A(KiB)':>15}"
        f"{'RF(ms)':>10}"
    )

    print("-" * 87)

    for name, result in results.items():

        s = result["summary"]

        rf = s.get(
            "audio_coverage_ms",
            "-"
        )

        print(
            f"{name:<23}"
            f"{s['parameters']:>10,}"
            f"{s['macs']:>14,}"
            f"{s['int8_parameter_bytes']/1024:>15.2f}"
            f"{s['int8_peak_activation_bytes']/1024:>15.2f}"
            f"{str(rf):>10}"
        )

    print("\nAll resource verification tests passed!")


# ==========================================
# Visualization
# ==========================================

def plot_results(results, output_dir):

    names = list(results)

    summaries = [
        results[name]["summary"]
        for name in names
    ]

    metrics = [

        (
            "parameters",
            "Trainable parameters",
            1
        ),

        (
            "macs",
            "MACs per inference",
            1
        ),

        (
            "int8_parameter_bytes",
            "INT8 parameter memory (KiB)",
            1024
        ),

        (
            "int8_peak_activation_bytes",
            "INT8 peak live activations (KiB)",
            1024
        )
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
        constrained_layout=True
    )

    colors = [
        "tab:green"
        if name == "Strided CNN"
        else "tab:blue"
        for name in names
    ]

    for ax, (key, title, divisor) in zip(
        axes.flat,
        metrics
    ):

        values = [
            s[key] / divisor
            for s in summaries
        ]

        bars = ax.barh(
            names,
            values,
            color=colors
        )

        ax.invert_yaxis()

        ax.set_title(title)

        ax.grid(
            axis="x",
            alpha=0.25
        )

        labels = [
            f"{v:,.0f}"
            if divisor == 1
            else f"{v:.2f}"
            for v in values
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=3,
            fontsize=8
        )

        ax.set_xlim(
            0,
            max(values) * 1.25
        )

    fig.suptitle(
        "CNN Architecture Resource Comparison"
    )

    path = (
        output_dir
        / "architecture_complexity.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("\nSaved:", path)

    # --------------------------------------
    # Layer-level bottleneck analysis
    # --------------------------------------

    layers = results["Strided CNN"]["layers"]

    layer_names = [
        layer["name"]
        for layer in layers
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
        constrained_layout=True
    )

    layer_metrics = [

        (
            "parameters",
            "Trainable parameters"
        ),

        (
            "macs",
            "MACs"
        ),

        (
            "live_elements",
            "INT8 live activation bytes"
        )
    ]

    for ax, (key, title) in zip(
        axes,
        layer_metrics
    ):

        values = [
            layer[key]
            for layer in layers
        ]

        peak = int(np.argmax(values))

        bars = ax.bar(
            layer_names,
            values,
            color=[
                "tab:orange"
                if i == peak
                else "tab:blue"
                for i in range(len(values))
            ]
        )

        ax.set_title(title)

        ax.tick_params(
            axis="x",
            rotation=25
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.bar_label(
            bars,
            fmt="%.0f",
            padding=3
        )

        ax.set_ylim(
            0,
            max(values) * 1.2
        )

    fig.suptitle(
        "Strided CNN: Layer-Level Bottlenecks"
    )

    path = (
        output_dir
        / "layer_bottlenecks.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)

    # --------------------------------------
    # Receptive field versus complexity
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 7),
        constrained_layout=True
    )

    for name, result in results.items():

        s = result["summary"]

        if "audio_coverage_ms" not in s:
            continue

        ax.scatter(
            s["macs"],
            s["audio_coverage_ms"],
            s=50 + s["parameters"] / 80,
            alpha=0.75
        )

        offset = (
            (6, -12)
            if name == "Strided + Flatten"
            else (6, 6)
        )

        ax.annotate(
            name,
            (
                s["macs"],
                s["audio_coverage_ms"]
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=9
        )

    ax.set_xlabel("MACs per inference")
    ax.set_ylabel("Nominal audio coverage (ms)")

    ax.set_title(
        "Receptive Field versus Computational Cost"
    )

    ax.grid(alpha=0.25)

    ax.margins(x=0.18, y=0.12)

    path = (
        output_dir
        / "receptive_field_complexity.png"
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

    print("CNN Computational Complexity Experiment")
    print("=======================================")

    architectures = create_architectures()

    verify_manual(architectures)

    results = compare_architectures(
        architectures
    )

    print_comparison(results)

    output_dir = (
        RESULTS_DIR / "cnn_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        output_dir
        / "complexity_results.json"
    )

    report = {
        "assumptions": {
            "input_shape": INPUT_SHAPE,
            "num_classes": NUM_CLASSES,
            "batch_size": 1,
            "int8_weight_bytes": 1,
            "int32_bias_bytes": 4,
            "fp32_bytes": 4,
            "fused_relu": True,
            "flatten_is_view": True,
            "pooling_type": "max",
            "macs_include_padding": True,
            "scratch_memory_included": False,
            "quantization_metadata_included": False,
            "softmax_included": False,
            "peak_memory_method":
                "maximum adjacent input/output tensors"
        },
        "architectures": results
    }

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

    plot_results(
        results,
        output_dir
    )


if __name__ == "__main__":
    main()
