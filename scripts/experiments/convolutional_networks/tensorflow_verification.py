
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from scripts.project_paths import (
    MODELS_DIR,
    RESULTS_DIR,
)

from scripts.experiments.convolutional_networks.cnn_inference import (
    CNN,
    load_split,
    load_samples,
    INPUT_SHAPE,
    SEED,
)

from scripts.experiments.neural_networks.loss_functions import (
    softmax,
    sparse_cross_entropy,
)


MODEL_DIR = MODELS_DIR / "cnn_experiments"

RESULT_DIR = RESULTS_DIR / "cnn_experiments"

ATOL = 1e-5
RTOL = 1e-5

LAYER_NAMES = [
    "conv1",
    "conv2",
    "conv3",
    "gap",
    "logits",
    "probabilities",
]


# ==========================================
# Keras reference model
# ==========================================

def build_keras_model(architecture):

    if architecture not in (
        "standard",
        "separable"
    ):
        raise ValueError("Invalid architecture")

    inputs = tf.keras.Input(
        shape=INPUT_SHAPE,
        dtype=tf.float32,
        name="input"
    )

    x = tf.keras.layers.Conv2D(
        filters=8,
        kernel_size=3,
        strides=1,
        padding="same",
        activation="relu",
        name="conv1"
    )(inputs)

    conv1 = x

    for name, filters in (
        ("conv2", 16),
        ("conv3", 32)
    ):

        if architecture == "standard":

            layer = tf.keras.layers.Conv2D(
                filters=filters,
                kernel_size=3,
                strides=2,
                padding="same",
                activation="relu",
                name=name
            )

        else:

            layer = tf.keras.layers.SeparableConv2D(
                filters=filters,
                kernel_size=3,
                strides=2,
                padding="same",
                depth_multiplier=1,
                activation="relu",
                name=name
            )

        x = layer(x)

        if name == "conv2":
            conv2 = x
        else:
            conv3 = x

    gap = tf.keras.layers.GlobalAveragePooling2D(
        name="gap"
    )(x)

    logits = tf.keras.layers.Dense(
        units=3,
        activation=None,
        name="logits"
    )(gap)

    probabilities = tf.keras.layers.Softmax(
        name="probabilities"
    )(logits)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=logits,
        name=f"{architecture}_cnn"
    )

    inspection_model = tf.keras.Model(
        inputs=inputs,
        outputs=[
            conv1,
            conv2,
            conv3,
            gap,
            logits,
            probabilities
        ],
        name=f"{architecture}_inspection"
    )

    return model, inspection_model


# ==========================================
# Weight mapping
# ==========================================

def get_weight_mapping(architecture):

    mapping = {

        "conv1": [
            "conv1_kernel",
            "conv1_bias"
        ],

        "logits": [
            "dense_kernel",
            "dense_bias"
        ],
    }

    for name in ("conv2", "conv3"):

        if architecture == "standard":

            mapping[name] = [
                f"{name}_kernel",
                f"{name}_bias"
            ]

        else:

            mapping[name] = [
                f"{name}_depthwise",
                f"{name}_pointwise",
                f"{name}_bias"
            ]

    return mapping


# ==========================================
# NumPy -> Keras
# ==========================================

def numpy_to_keras(numpy_model, keras_model):

    mapping = get_weight_mapping(
        numpy_model.architecture
    )

    for layer_name, parameter_names in (
        mapping.items()
    ):

        weights = [

            numpy_model.parameters[name]

            for name in parameter_names
        ]

        layer = keras_model.get_layer(
            layer_name
        )

        layer.set_weights(weights)

        restored = layer.get_weights()

        for original, copied in zip(
            weights,
            restored
        ):

            np.testing.assert_array_equal(
                original,
                copied
            )

    assert (
        keras_model.count_params()
        == numpy_model.num_parameters
    )


# ==========================================
# Keras -> NumPy
# ==========================================

def keras_to_numpy(keras_model, numpy_model):

    mapping = get_weight_mapping(
        numpy_model.architecture
    )

    for layer_name, parameter_names in (
        mapping.items()
    ):

        weights = keras_model.get_layer(
            layer_name
        ).get_weights()

        assert len(weights) == len(
            parameter_names
        )

        for name, value in zip(
            parameter_names,
            weights
        ):

            expected = numpy_model.parameters[name]

            assert value.shape == expected.shape

            assert value.dtype == np.float32

            assert np.all(np.isfinite(value))

            numpy_model.parameters[name] = (
                value.copy()
            )


# ==========================================
# Weight transfer verification
# ==========================================

def verify_weight_transfer(
    numpy_model,
    keras_model
):

    print("\n--- Weight Transfer ---")

    numpy_to_keras(
        numpy_model,
        keras_model
    )

    restored = CNN(
        architecture=numpy_model.architecture,
        seed=123
    )

    keras_to_numpy(
        keras_model,
        restored
    )

    for name, value in (
        numpy_model.parameters.items()
    ):

        np.testing.assert_array_equal(

            value,

            restored.parameters[name]
        )

    print("NumPy -> Keras: passed")

    print("Keras -> NumPy: passed")

    print(
        "NumPy parameters:",
        numpy_model.num_parameters
    )

    print(
        "Keras parameters:",
        keras_model.count_params()
    )

    print("Weight transfer passed!")


# ==========================================
# Numerical comparison
# ==========================================

def compare_arrays(actual, expected):

    assert actual.shape == expected.shape

    assert np.all(np.isfinite(actual))

    assert np.all(np.isfinite(expected))

    difference = np.abs(
        actual - expected
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL
    )

    return {

        "shape": list(actual.shape),

        "max_error": float(
            difference.max()
        ),

        "mean_error": float(
            difference.mean()
        ),

        "rmse": float(
            np.sqrt(
                np.mean(difference ** 2)
            )
        ),
    }


# ==========================================
# Layer-by-layer verification
# ==========================================

def verify_intermediates(
    numpy_model,
    inspection_model,
    inputs,
    description
):

    print(f"\n--- {description} ---")

    logits, numpy_activations = (
        numpy_model.forward(
            inputs,
            return_intermediates=True
        )
    )

    numpy_activations["probabilities"] = (
        softmax(logits)
    )

    keras_outputs = inspection_model(
        inputs,
        training=False
    )

    keras_activations = {

        name: tensor.numpy()

        for name, tensor in zip(
            LAYER_NAMES,
            keras_outputs
        )
    }

    results = {}

    print(
        f"{'Layer':<16}"
        f"{'Shape':<22}"
        f"{'Max error':>14}"
        f"{'Mean error':>14}"
    )

    print("-" * 66)

    for name in LAYER_NAMES:

        result = compare_arrays(

            numpy_activations[name],

            keras_activations[name]
        )

        results[name] = result

        print(
            f"{name:<16}"
            f"{str(tuple(result['shape'])):<22}"
            f"{result['max_error']:>14.6e}"
            f"{result['mean_error']:>14.6e}"
        )

    print("Layer verification passed!")

    return results


# ==========================================
# Multiple input configurations
# ==========================================

def verify_input_cases(
    numpy_model,
    inspection_model
):

    rng = np.random.default_rng(SEED)

    samples, _ = load_samples()

    cases = {

        "Real MFCC samples":
            samples,

        "Zero input":
            np.zeros(
                (1, *INPUT_SHAPE),
                dtype=np.float32
            ),

        "Constant input":
            np.ones(
                (1, *INPUT_SHAPE),
                dtype=np.float32
            ),

        "Random batch 1":
            rng.normal(
                size=(1, *INPUT_SHAPE)
            ).astype(np.float32),

        "Random batch 8":
            rng.normal(
                size=(8, *INPUT_SHAPE)
            ).astype(np.float32),

        "Random batch 32":
            rng.normal(
                size=(32, *INPUT_SHAPE)
            ).astype(np.float32),
    }

    results = {}

    for name, inputs in cases.items():

        results[name] = verify_intermediates(
            numpy_model,
            inspection_model,
            inputs,
            name
        )

    return results


# ==========================================
# Nonzero bias verification
# ==========================================

def verify_nonzero_biases(
    numpy_model,
    keras_model,
    inspection_model
):

    print("\n--- Nonzero Bias Verification ---")

    rng = np.random.default_rng(SEED)

    originals = {

        name: value.copy()

        for name, value in (
            numpy_model.parameters.items()
        )

        if name.endswith("_bias")
    }

    try:

        for name in originals:

            shape = originals[name].shape

            numpy_model.parameters[name] = (
                rng.normal(
                    0,
                    0.2,
                    size=shape
                ).astype(np.float32)
            )

        numpy_to_keras(
            numpy_model,
            keras_model
        )

        inputs = rng.normal(
            size=(4, *INPUT_SHAPE)
        ).astype(np.float32)

        results = verify_intermediates(
            numpy_model,
            inspection_model,
            inputs,
            "Nonzero bias inputs"
        )

    finally:

        for name, value in originals.items():

            numpy_model.parameters[name] = value

        numpy_to_keras(
            numpy_model,
            keras_model
        )

    print("Original biases restored!")

    return results


# ==========================================
# Complete validation dataset
# ==========================================

def verify_validation_dataset(
    numpy_model,
    keras_model,
    X,
    y,
    batch_size=32
):

    print("\n--- Full Validation Verification ---")

    numpy_outputs = []
    keras_outputs = []

    for start in range(
        0,
        len(X),
        batch_size
    ):

        batch = X[
            start:start + batch_size
        ]

        numpy_outputs.append(
            numpy_model.forward(batch)
        )

        keras_outputs.append(

            keras_model(
                batch,
                training=False
            ).numpy()
        )

    numpy_logits = np.concatenate(
        numpy_outputs,
        axis=0
    )

    keras_logits = np.concatenate(
        keras_outputs,
        axis=0
    )

    logit_errors = compare_arrays(
        numpy_logits,
        keras_logits
    )

    numpy_probabilities = softmax(
        numpy_logits
    )

    keras_probabilities = tf.nn.softmax(
        keras_logits,
        axis=-1
    ).numpy()

    probability_errors = compare_arrays(
        numpy_probabilities,
        keras_probabilities
    )

    numpy_predictions = np.argmax(
        numpy_logits,
        axis=1
    )

    keras_predictions = np.argmax(
        keras_logits,
        axis=1
    )

    agreement = float(
        np.mean(
            numpy_predictions
            == keras_predictions
        )
    )

    numpy_accuracy = float(
        np.mean(numpy_predictions == y)
    )

    keras_accuracy = float(
        np.mean(keras_predictions == y)
    )

    numpy_loss = float(
        sparse_cross_entropy(
            numpy_logits,
            y
        )
    )

    keras_loss = float(

        tf.reduce_mean(

            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y,
                logits=keras_logits
            )

        ).numpy()
    )

    np.testing.assert_allclose(
        numpy_loss,
        keras_loss,
        atol=ATOL,
        rtol=RTOL
    )

    mismatches = np.flatnonzero(
        numpy_predictions != keras_predictions
    )

    # Small rounding errors can change argmax
    # when two logits are nearly identical.

    for index in mismatches:

        ordered = np.sort(
            numpy_logits[index]
        )

        margin = ordered[-1] - ordered[-2]

        error = np.max(
            np.abs(
                numpy_logits[index]
                - keras_logits[index]
            )
        )

        assert margin <= 2 * error + 1e-7

    print("Samples:", len(X))

    print(
        "Maximum logit difference:",
        logit_errors["max_error"]
    )

    print(
        "Maximum probability difference:",
        probability_errors["max_error"]
    )

    print(
        f"Prediction agreement: "
        f"{100 * agreement:.6f}%"
    )

    print(
        "Prediction mismatches:",
        len(mismatches)
    )

    print(
        f"NumPy accuracy: "
        f"{100 * numpy_accuracy:.4f}%"
    )

    print(
        f"Keras accuracy: "
        f"{100 * keras_accuracy:.4f}%"
    )

    print(
        f"NumPy loss: {numpy_loss:.8f}"
    )

    print(
        f"Keras loss: {keras_loss:.8f}"
    )

    print(
        "Loss difference:",
        abs(numpy_loss - keras_loss)
    )

    print("Validation verification passed!")

    return {

        "samples": len(X),

        "logit_errors": logit_errors,

        "probability_errors":
            probability_errors,

        "prediction_agreement":
            agreement,

        "prediction_mismatches":
            int(len(mismatches)),

        "numpy_accuracy":
            numpy_accuracy,

        "keras_accuracy":
            keras_accuracy,

        "numpy_loss":
            numpy_loss,

        "keras_loss":
            keras_loss,
    }


# ==========================================
# Keras model serialization
# ==========================================

def verify_keras_serialization(
    numpy_model,
    keras_model,
    samples
):

    print("\n--- Keras Serialization ---")

    path = (

        MODEL_DIR

        / f"{numpy_model.architecture}_untrained.keras"
    )

    keras_model.save(path)

    restored = tf.keras.models.load_model(
        path,
        compile=False
    )

    original = keras_model(
        samples,
        training=False
    ).numpy()

    recovered = restored(
        samples,
        training=False
    ).numpy()

    errors = compare_arrays(
        original,
        recovered
    )

    # Restore the saved Keras weights
    # into a new NumPy inference engine.

    recovered_numpy = CNN(
        architecture=numpy_model.architecture,
        seed=123
    )

    keras_to_numpy(
        restored,
        recovered_numpy
    )

    numpy_output = recovered_numpy.forward(
        samples
    )

    roundtrip_errors = compare_arrays(
        numpy_output,
        recovered
    )

    print("Saved:", path)

    print(
        "Keras model file size:",
        path.stat().st_size,
        "bytes"
    )

    print(
        "Serialization error:",
        errors["max_error"]
    )

    print(
        "Keras -> NumPy round-trip error:",
        roundtrip_errors["max_error"]
    )

    print("Serialization passed!")

    return {

        "file_size": path.stat().st_size,

        "serialization_errors": errors,

        "roundtrip_errors":
            roundtrip_errors,
    }


# ==========================================
# Performance benchmark
# ==========================================

def benchmark(
    numpy_model,
    keras_model,
    X
):

    print("\n--- Performance Benchmark ---")

    results = {}

    # Compile a TensorFlow inference graph.
    # Compilation occurs before measurement.

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=(None, *INPUT_SHAPE),
                dtype=tf.float32
            )
        ]
    )
    def graph_inference(inputs):

        return keras_model(
            inputs,
            training=False
        )

    for batch_size in (1, 8, 32):

        batch = X[:batch_size]

        tensor = tf.convert_to_tensor(
            batch
        )

        functions = {

            "numpy":

                lambda: numpy_model.forward(
                    batch
                ),

            "keras_eager":

                lambda: keras_model(
                    tensor,
                    training=False
                ).numpy(),

            "keras_graph":

                lambda: graph_inference(
                    tensor
                ).numpy(),
        }

        expected = numpy_model.forward(
            batch
        )

        print(f"\nBatch size: {batch_size}")

        results[str(batch_size)] = {}

        for name, function in (
            functions.items()
        ):

            compare_arrays(
                function(),
                expected
            )

            for _ in range(10):

                function()

            times = []

            for _ in range(100):

                start = time.perf_counter_ns()

                function()

                end = time.perf_counter_ns()

                times.append(
                    (end - start) / 1000
                )

            median = float(
                np.median(times)
            )

            p95 = float(
                np.percentile(times, 95)
            )

            results[str(batch_size)][name] = {

                "median_us": median,

                "p95_us": p95,

                "amortized_us":
                    median / batch_size,

                "throughput":
                    batch_size * 1e6 / median,
            }

            print(
                f"{name:<16}"
                f"Median: {median:>10.3f} us  "
                f"P95: {p95:>10.3f} us"
            )

    return results


# ==========================================
# Numerical error visualization
# ==========================================

def plot_errors(results):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        constrained_layout=True
    )

    for ax, architecture in zip(
        axes,
        ("standard", "separable")
    ):

        cases = results[architecture][
            "input_cases"
        ]

        maximum_errors = []

        mean_errors = []

        for name in LAYER_NAMES:

            maximum_errors.append(

                max(

                    case[name]["max_error"]

                    for case in cases.values()
                )
            )

            mean_errors.append(

                max(

                    case[name]["mean_error"]

                    for case in cases.values()
                )
            )

        positions = np.arange(
            len(LAYER_NAMES)
        )

        width = 0.35

        # Use a plotting floor for exact zeros.

        ax.bar(
            positions - width / 2,
            np.maximum(
                maximum_errors,
                1e-12
            ),
            width,
            label="Maximum error"
        )

        ax.bar(
            positions + width / 2,
            np.maximum(
                mean_errors,
                1e-12
            ),
            width,
            label="Largest case mean error"
        )

        ax.axhline(
            ATOL,
            linestyle="--",
            color="red",
            label="Absolute tolerance"
        )

        ax.set_yscale("log")

        ax.set_xticks(
            positions,
            LAYER_NAMES,
            rotation=30
        )

        ax.set_ylabel("Absolute error")

        ax.set_title(
            architecture.upper()
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "NumPy vs TensorFlow Layer Verification"
    )

    path = (
        RESULT_DIR
        / "tensorflow_layer_errors.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


# ==========================================
# Benchmark visualization
# ==========================================

def plot_benchmarks(results):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        constrained_layout=True
    )

    methods = [
        "numpy",
        "keras_eager",
        "keras_graph"
    ]

    labels = [
        "NumPy",
        "Keras eager",
        "Keras graph"
    ]

    batch_sizes = ["1", "8", "32"]

    positions = np.arange(3)

    width = 0.25

    for ax, architecture in zip(
        axes,
        ("standard", "separable")
    ):

        timings = results[architecture][
            "benchmark"
        ]

        for i, method in enumerate(methods):

            values = [

                timings[batch][method][
                    "amortized_us"
                ]

                for batch in batch_sizes
            ]

            ax.bar(

                positions + (i - 1) * width,

                values,

                width,

                label=labels[i]
            )

        ax.set_xticks(
            positions,
            batch_sizes
        )

        ax.set_xlabel("Batch size")

        ax.set_ylabel(
            "Amortized latency (us/sample)"
        )

        ax.set_title(
            architecture.upper()
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "NumPy and TensorFlow Inference Performance"
    )

    path = (
        RESULT_DIR
        / "tensorflow_inference_benchmark.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


# ==========================================
# Main experiment
# ==========================================

def main():

    print("Complete TensorFlow Reference Verification")
    print("==========================================")

    tf.keras.utils.set_random_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("TensorFlow:", tf.__version__)

    print("Keras:", tf.keras.__version__)

    samples, _ = load_samples()

    X_val, y_val = load_split(
        "validation"
    )

    results = {}

    for architecture in (
        "standard",
        "separable"
    ):

        print("\n" + "=" * 60)

        print(
            "Architecture:",
            architecture.upper()
        )

        print("=" * 60)

        numpy_model = CNN(
            architecture=architecture
        )

        # Use the exact weights saved during
        # Stage 7.3.8.

        path = (

            MODEL_DIR

            / f"{architecture}_untrained.npz"
        )

        numpy_model.load(path)

        keras_model, inspection_model = (
            build_keras_model(
                architecture
            )
        )

        verify_weight_transfer(
            numpy_model,
            keras_model
        )

        print("\nKeras architecture:")

        keras_model.summary()

        input_cases = verify_input_cases(
            numpy_model,
            inspection_model
        )

        bias_results = verify_nonzero_biases(
            numpy_model,
            keras_model,
            inspection_model
        )

        validation = verify_validation_dataset(
            numpy_model,
            keras_model,
            X_val,
            y_val
        )

        serialization = verify_keras_serialization(
            numpy_model,
            keras_model,
            samples
        )

        timings = benchmark(
            numpy_model,
            keras_model,
            X_val
        )

        results[architecture] = {

            "parameters":
                numpy_model.num_parameters,

            "macs_per_sample":
                numpy_model.macs_per_sample,

            "input_cases":
                input_cases,

            "nonzero_bias_verification":
                bias_results,

            "validation":
                validation,

            "serialization":
                serialization,

            "benchmark":
                timings,
        }

    print("\n--- Overall Verification ---")

    for architecture, result in (
        results.items()
    ):

        maximum_error = max(

            layer["max_error"]

            for case in result[
                "input_cases"
            ].values()

            for layer in case.values()
        )

        agreement = result[
            "validation"
        ][
            "prediction_agreement"
        ]

        print(f"\n{architecture.upper()}")

        print(
            "Maximum intermediate error:",
            maximum_error
        )

        print(
            f"Prediction agreement: "
            f"{100 * agreement:.6f}%"
        )

    report = {

        "tensorflow_version":
            tf.__version__,

        "seed":
            SEED,

        "absolute_tolerance":
            ATOL,

        "relative_tolerance":
            RTOL,

        "trained":
            False,

        "test_dataset_used":
            False,

        "architectures":
            results,
    }

    path = (

        RESULT_DIR

        / "tensorflow_verification_results.json"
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

    plot_errors(results)

    plot_benchmarks(results)

    print(
        "\nAll TensorFlow reference "
        "verification tests passed!"
    )

    plt.show()


if __name__ == "__main__":

    main()
