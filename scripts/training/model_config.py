
from dataclasses import dataclass, asdict
from math import ceil, prod
import json

import matplotlib.pyplot as plt

from scripts.project_paths import RESULTS_DIR

from scripts.training.design_requirements import (
    AUDIO,
    CLASSIFICATION,
    TIMING,
    evaluate_model_budget,
)


# ==========================================
# Architecture configuration
# ==========================================

@dataclass(frozen=True)
class ConvSpec:
    filters: int
    kernel_size: tuple = (3, 3)
    strides: tuple = (1, 1)
    operation: str = "standard"
    padding: str = "same"
    activation: str = "relu"


@dataclass(frozen=True)
class ArchitectureConfig:
    identifier: str
    name: str
    description: str

    family: str = "cnn"

    convolutions: tuple = ()

    dense_units: tuple = ()

    head: str = "gap"


# ==========================================
# Architecture candidates
# ==========================================

ARCHITECTURES = {

    "A0": ArchitectureConfig(
        identifier="A0",
        name="MLP Reference",
        description="Previously trained MLP baseline",
        family="mlp",
        dense_units=(32, 16),
        head="flatten",
    ),

    "A1": ArchitectureConfig(
        identifier="A1",
        name="CNN Baseline",
        description="Standard convolution reference",
        convolutions=(
            ConvSpec(8),
            ConvSpec(16, strides=(2, 2)),
            ConvSpec(32, strides=(2, 2)),
        ),
    ),

    "A2": ArchitectureConfig(
        identifier="A2",
        name="DS-CNN Baseline",
        description="Lightweight separable CNN",
        convolutions=(
            ConvSpec(8),
            ConvSpec(
                16,
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                32,
                strides=(2, 2),
                operation="separable",
            ),
        ),
    ),

    "A3": ArchitectureConfig(
        identifier="A3",
        name="DS-CNN Wide",
        description="Increased channel capacity",
        convolutions=(
            ConvSpec(16),
            ConvSpec(
                32,
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                64,
                strides=(2, 2),
                operation="separable",
            ),
        ),
    ),

    "A4": ArchitectureConfig(
        identifier="A4",
        name="DS-CNN Deep",
        description="Additional convolutional layer",
        convolutions=(
            ConvSpec(8),
            ConvSpec(
                16,
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                32,
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                32,
                operation="separable",
            ),
        ),
    ),

    "A5": ArchitectureConfig(
        identifier="A5",
        name="DS-CNN Temporal",
        description="Larger temporal kernels",
        convolutions=(
            ConvSpec(
                8,
                kernel_size=(5, 3),
            ),
            ConvSpec(
                16,
                kernel_size=(5, 3),
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                32,
                kernel_size=(5, 3),
                strides=(2, 2),
                operation="separable",
            ),
        ),
    ),

    "A6": ArchitectureConfig(
        identifier="A6",
        name="DS-CNN Early",
        description="Early spatial downsampling",
        convolutions=(
            ConvSpec(
                8,
                strides=(2, 2),
            ),
            ConvSpec(
                16,
                strides=(2, 2),
                operation="separable",
            ),
            ConvSpec(
                32,
                operation="separable",
            ),
        ),
    ),
}


# ==========================================
# Configuration validation
# ==========================================

def verify_config(config):

    assert config.family in ("mlp", "cnn")

    assert config.head in ("flatten", "gap")

    if config.family == "mlp":

        assert not config.convolutions
        assert config.head == "flatten"
        assert config.dense_units

    else:

        assert config.convolutions

        assert (
            config.convolutions[0].operation
            == "standard"
        )

    for layer in config.convolutions:

        assert layer.filters > 0

        assert len(layer.kernel_size) == 2

        assert len(layer.strides) == 2

        assert all(
            k > 0 for k in layer.kernel_size
        )

        assert all(
            s > 0 for s in layer.strides
        )

        assert layer.operation in (
            "standard",
            "separable",
        )

        assert layer.padding == "same"

        assert layer.activation == "relu"

    assert all(
        units > 0
        for units in config.dense_units
    )


# ==========================================
# Individual operation resource analysis
# ==========================================

def operation_cost(
    name,
    input_shape,
    output_shape,
    weights=0,
    biases=0,
    macs=0,
):

    input_elements = prod(input_shape)

    output_elements = prod(output_shape)

    return {
        "name": name,
        "input_shape": input_shape,
        "output_shape": output_shape,

        "weights": weights,
        "biases": biases,

        "parameters": weights + biases,

        "macs": macs,

        "fp32_parameter_bytes":
            4 * (weights + biases),

        "int8_parameter_bytes":
            weights + 4 * biases,

        "output_elements": output_elements,

        "live_elements":
            input_elements + output_elements,
    }


# ==========================================
# Convolution resource analysis
# ==========================================

def profile_convolution(
    name,
    input_shape,
    spec,
):

    height, width, channels = input_shape

    kh, kw = spec.kernel_size

    sh, sw = spec.strides

    oh = ceil(height / sh)

    ow = ceil(width / sw)

    output_shape = (
        oh,
        ow,
        spec.filters,
    )

    spatial_positions = oh * ow

    if spec.operation == "standard":

        weights = (
            kh * kw
            * channels
            * spec.filters
        )

        operations = [
            operation_cost(
                name=name,
                input_shape=input_shape,
                output_shape=output_shape,
                weights=weights,
                biases=spec.filters,
                macs=spatial_positions * weights,
            )
        ]

    else:

        # Depth multiplier = 1.
        # No independent depthwise bias.

        intermediate_shape = (
            oh,
            ow,
            channels,
        )

        depthwise_weights = (
            kh * kw * channels
        )

        pointwise_weights = (
            channels * spec.filters
        )

        operations = [

            operation_cost(
                name=f"{name}_depthwise",
                input_shape=input_shape,
                output_shape=intermediate_shape,
                weights=depthwise_weights,
                biases=0,
                macs=(
                    spatial_positions
                    * depthwise_weights
                ),
            ),

            operation_cost(
                name=f"{name}_pointwise",
                input_shape=intermediate_shape,
                output_shape=output_shape,
                weights=pointwise_weights,
                biases=spec.filters,
                macs=(
                    spatial_positions
                    * pointwise_weights
                ),
            ),
        ]

    return output_shape, operations


# ==========================================
# Complete architecture analysis
# ==========================================

def profile_architecture(config):

    verify_config(config)

    shape = AUDIO.input_shape

    operations = []

    receptive_field = [1, 1]

    jump = [1, 1]

    for index, spec in enumerate(
        config.convolutions,
        start=1,
    ):

        shape, costs = profile_convolution(
            name=f"conv{index}",
            input_shape=shape,
            spec=spec,
        )

        operations.extend(costs)

        for axis in range(2):

            receptive_field[axis] += (
                spec.kernel_size[axis] - 1
            ) * jump[axis]

            jump[axis] *= spec.strides[axis]

    if config.head == "gap":

        channels = shape[-1]

        operations.append(
            operation_cost(
                name="gap",
                input_shape=shape,
                output_shape=(channels,),
            )
        )

        shape = (channels,)

    else:

        # Flatten is treated as a view.
        shape = (prod(shape),)

    dense_sizes = (
        *config.dense_units,
        CLASSIFICATION.num_classes,
    )

    for index, units in enumerate(
        dense_sizes,
        start=1,
    ):

        weights = prod(shape) * units

        output_shape = (units,)

        operations.append(
            operation_cost(
                name=f"dense{index}",
                input_shape=shape,
                output_shape=output_shape,
                weights=weights,
                biases=units,
                macs=weights,
            )
        )

        shape = output_shape

    parameters = sum(
        op["parameters"]
        for op in operations
    )

    macs = sum(
        op["macs"]
        for op in operations
    )

    fp32_parameter_bytes = sum(
        op["fp32_parameter_bytes"]
        for op in operations
    )

    int8_parameter_bytes = sum(
        op["int8_parameter_bytes"]
        for op in operations
    )

    peak_elements = max(
        op["live_elements"]
        for op in operations
    )

    if config.family == "cnn":

        temporal_coverage_ms = (
            AUDIO.frame_duration_ms
            + (receptive_field[0] - 1)
            * AUDIO.frame_step_ms
        )

    else:

        receptive_field = None
        jump = None
        temporal_coverage_ms = None

    budget = evaluate_model_budget(
        parameters=parameters,
        macs=macs,
        parameter_bytes=int8_parameter_bytes,
        activation_bytes=peak_elements,
    )

    preferred_count = sum(
        metric["status"] == "PREFERRED"
        for metric in budget.values()
    )

    upper_limits_passed = all(
        metric["status"] != "EXCEEDED"
        for metric in budget.values()
    )

    return {

        "identifier": config.identifier,

        "name": config.name,

        "parameters": parameters,

        "macs": macs,

        "macs_per_second": (
            macs * TIMING.inferences_per_second
        ),

        "fp32_parameter_bytes":
            fp32_parameter_bytes,

        "int8_parameter_bytes":
            int8_parameter_bytes,

        "peak_fp32_activation_bytes":
            4 * peak_elements,

        "peak_int8_activation_bytes":
            peak_elements,

        "receptive_field": receptive_field,

        "effective_stride": jump,

        "temporal_coverage_ms":
            temporal_coverage_ms,

        "output_shape": shape,

        "budget": budget,

        "preferred_budgets_satisfied":
            preferred_count,

        "upper_limits_passed":
            upper_limits_passed,

        "operations": operations,
    }


# ==========================================
# Baseline regression verification
# ==========================================

def verify_baselines(profiles):

    expected = {

        "A0": (20995, 20944, 21148, 669),

        "A1": (5987, 487176, 6164, 7896),

        "A2": (1083, 115072, 1260, 6496),
    }

    for identifier, values in expected.items():

        profile = profiles[identifier]

        actual = (
            profile["parameters"],
            profile["macs"],
            profile["int8_parameter_bytes"],
            profile["peak_int8_activation_bytes"],
        )

        assert actual == values, (
            identifier,
            actual,
            values,
        )

        print(
            f"{identifier} baseline regression: passed"
        )

    for profile in profiles.values():

        assert profile["output_shape"] == (
            CLASSIFICATION.num_classes,
        )

        assert profile["parameters"] > 0

        assert profile["macs"] > 0

    print("All output shapes verified!")


# ==========================================
# Keras reference verification
# ==========================================

def verify_keras(config, profile):

    import tensorflow as tf

    inputs = tf.keras.Input(
        shape=AUDIO.input_shape
    )

    x = inputs

    for spec in config.convolutions:

        layer_type = (
            tf.keras.layers.Conv2D
            if spec.operation == "standard"
            else tf.keras.layers.SeparableConv2D
        )

        x = layer_type(
            filters=spec.filters,
            kernel_size=spec.kernel_size,
            strides=spec.strides,
            padding=spec.padding,
            activation=spec.activation,
        )(x)

    if config.head == "gap":

        x = tf.keras.layers.GlobalAveragePooling2D()(x)

    else:

        x = tf.keras.layers.Flatten()(x)

    for units in config.dense_units:

        x = tf.keras.layers.Dense(
            units,
            activation="relu",
        )(x)

    outputs = tf.keras.layers.Dense(
        CLASSIFICATION.num_classes
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
    )

    assert (
        model.count_params()
        == profile["parameters"]
    )

    assert model.output_shape == (
        None,
        CLASSIFICATION.num_classes,
    )

    # Verify parameter counts and output
    # shapes for individual logical layers.

    expected_layers = []

    operations = profile["operations"]

    index = 0

    while index < len(operations):

        operation = operations[index]

        if operation["name"].endswith("_depthwise"):

            pointwise = operations[index + 1]

            expected_layers.append((
                pointwise["output_shape"],
                operation["parameters"]
                + pointwise["parameters"],
            ))

            index += 2

        else:

            expected_layers.append((
                operation["output_shape"],
                operation["parameters"],
            ))

            index += 1

    keras_layers = [

        layer

        for layer in model.layers

        if not isinstance(
            layer,
            (
                tf.keras.layers.InputLayer,
                tf.keras.layers.Flatten,
            ),
        )
    ]

    assert len(keras_layers) == len(
        expected_layers
    )

    for layer, expected in zip(
        keras_layers,
        expected_layers,
    ):

        shape, parameters = expected

        assert tuple(
            layer.output.shape[1:]
        ) == tuple(shape)

        assert layer.count_params() == parameters

    print(
        f"{config.identifier} Keras verification: passed"
    )


# ==========================================
# Reporting
# ==========================================

def print_profile(profile):

    print(
        f"\n{profile['identifier']} "
        f"- {profile['name']}"
    )

    print(
        f"{'Operation':<22}"
        f"{'Output':<20}"
        f"{'Params':>10}"
        f"{'MACs':>12}"
    )

    print("-" * 64)

    for op in profile["operations"]:

        print(
            f"{op['name']:<22}"
            f"{str(op['output_shape']):<20}"
            f"{op['parameters']:>10,}"
            f"{op['macs']:>12,}"
        )

    print("-" * 64)

    print(
        "Parameters:",
        profile["parameters"]
    )

    print(
        "MACs:",
        profile["macs"]
    )

    print(
        "INT8 parameter bytes:",
        profile["int8_parameter_bytes"]
    )

    print(
        "Peak INT8 activation bytes:",
        profile["peak_int8_activation_bytes"]
    )

    print(
        "Receptive field:",
        profile["receptive_field"]
    )

    print(
        "Temporal coverage:",
        profile["temporal_coverage_ms"]
    )

    print(
        "Preferred budgets:",
        f"{profile['preferred_budgets_satisfied']}/4"
    )

    print(
        "Upper limits satisfied:",
        profile["upper_limits_passed"]
    )


def print_comparison(profiles):

    print("\n--- Architecture Comparison ---")

    print(
        f"{'ID':<5}"
        f"{'Architecture':<22}"
        f"{'Params':>10}"
        f"{'MACs':>12}"
        f"{'P KiB':>10}"
        f"{'A KiB':>10}"
        f"{'RF ms':>9}"
        f"{'Budget':>9}"
    )

    print("-" * 87)

    for identifier, p in profiles.items():

        coverage = p["temporal_coverage_ms"]

        coverage = (
            str(coverage)
            if coverage is not None
            else "-"
        )

        print(
            f"{identifier:<5}"
            f"{p['name']:<22}"
            f"{p['parameters']:>10,}"
            f"{p['macs']:>12,}"
            f"{p['int8_parameter_bytes']/1024:>10.2f}"
            f"{p['peak_int8_activation_bytes']/1024:>10.2f}"
            f"{coverage:>9}"
            f'{p["preferred_budgets_satisfied"]:>7}/4'
        )


# ==========================================
# Visualization
# ==========================================

def plot_comparison(profiles, directory):

    identifiers = list(profiles)

    values = list(profiles.values())

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        constrained_layout=True,
    )

    metrics = (

        (
            "parameters",
            "Trainable parameters",
            1,
        ),

        (
            "macs",
            "MACs per inference",
            1,
        ),

        (
            "int8_parameter_bytes",
            "INT8 parameter memory (KiB)",
            1024,
        ),

        (
            "peak_int8_activation_bytes",
            "Peak INT8 activations (KiB)",
            1024,
        ),
    )

    for ax, metric in zip(
        axes.flat,
        metrics,
    ):

        key, title, divisor = metric

        data = [
            p[key] / divisor
            for p in values
        ]

        bars = ax.bar(
            identifiers,
            data,
        )

        ax.bar_label(
            bars,
            fmt="%.2f" if divisor > 1 else "%.0f",
            padding=3,
            fontsize=8,
        )

        ax.set_title(title)

        ax.set_ylim(
            0,
            max(data) * 1.2,
        )

        ax.grid(
            axis="y",
            alpha=0.25,
        )

    fig.suptitle(
        "TinyML Architecture Candidate Comparison"
    )

    path = directory / "candidate_resources.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    print("Saved:", path)

    # Receptive field versus computational cost.

    fig, ax = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True,
    )

    for identifier, p in profiles.items():

        if p["temporal_coverage_ms"] is None:

            continue

        ax.scatter(
            p["macs"],
            p["temporal_coverage_ms"],
            s=40 + p["parameters"] / 20,
            alpha=0.75,
        )

        ax.annotate(
            identifier,
            (
                p["macs"],
                p["temporal_coverage_ms"],
            ),
            xytext=(7, 7),
            textcoords="offset points",
        )

    ax.set_xlabel("MACs per inference")

    ax.set_ylabel(
        "Nominal temporal receptive field (ms)"
    )

    ax.set_title(
        "Receptive Field vs Computational Complexity"
    )

    ax.grid(alpha=0.25)

    path = directory / "candidate_tradeoffs.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    print("Saved:", path)


# ==========================================
# Main experiment
# ==========================================

def main():

    print("TinyML Architecture Candidates")
    print("==============================")

    directory = (
        RESULTS_DIR / "architecture_design"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    profiles = {}

    print("\n--- Architecture Profiling ---")

    for identifier, config in ARCHITECTURES.items():

        profile = profile_architecture(config)

        profiles[identifier] = profile

        print_profile(profile)

    print("\n--- Regression Verification ---")

    verify_baselines(profiles)

    print("\n--- Keras Verification ---")

    for identifier, config in ARCHITECTURES.items():

        verify_keras(
            config,
            profiles[identifier],
        )

    print_comparison(profiles)

    report = {

        "input_shape": AUDIO.input_shape,

        "classes": CLASSIFICATION.classes,

        "trained": False,

        "hardware_measured": False,

        "assumptions": {

            "depth_multiplier": 1,

            "depthwise_bias": False,

            "intermediate_activation": False,

            "weight_bytes": 1,

            "bias_bytes": 4,

            "activation_bytes": 1,

            "activation_memory":
                "Adjacent input and output tensors",

            "runtime_overhead_included": False,

            "macs_include_pooling": False,
        },

        "architectures": {

            identifier: {

                "configuration": asdict(config),

                "profile": profiles[identifier],
            }

            for identifier, config
            in ARCHITECTURES.items()
        },
    }

    path = directory / "architecture_candidates.json"

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nSaved:", path)

    plot_comparison(
        profiles,
        directory,
    )

    print(
        "\nAll architecture candidate checks passed!"
    )

    plt.show()


if __name__ == "__main__":

    main()
