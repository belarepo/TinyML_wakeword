
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
)

from scripts.project_paths import (
    NORMALIZED_DIR,
    MODELS_DIR,
    RESULTS_DIR,
)

from scripts.experiments.convolutional_networks.depthwise_separable import (
    calculate_geometry,
    separable_conv2d,
)

from scripts.experiments.neural_networks.loss_functions import (
    softmax,
    sparse_cross_entropy,
)


SEED = 42

INPUT_SHAPE = (49, 13, 1)

NUM_CLASSES = 3

CLASS_NAMES = [
    "yes",
    "unknown",
    "background",
]

MODEL_DIR = MODELS_DIR / "cnn_experiments"

RESULT_DIR = RESULTS_DIR / "cnn_experiments"


# ==========================================
# Basic neural network operations
# ==========================================

def relu(inputs):

    return np.maximum(
        inputs,
        np.float32(0)
    )


def global_average_pooling(inputs):

    if inputs.ndim != 4:

        raise ValueError(
            "Expected NHWC input"
        )

    return np.mean(
        inputs,
        axis=(1, 2),
        dtype=np.float32
    )


def standard_conv2d(
    inputs,
    kernel,
    bias,
    stride=(1, 1),
    padding="SAME"
):

    if inputs.ndim != 4:

        raise ValueError(
            "Expected NHWC input"
        )

    kh, kw, ci, co = kernel.shape

    if inputs.shape[-1] != ci:

        raise ValueError(
            "Channel mismatch"
        )

    if bias.shape != (co,):

        raise ValueError(
            "Invalid bias shape"
        )

    sh, sw = stride

    (oh, ow), pads = calculate_geometry(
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
        )
    )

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

    output = np.einsum(
        "bijcuv,uvco->bijo",
        windows,
        kernel,
        optimize=True
    )

    return output + bias


# ==========================================
# Complete CNN inference engine
# ==========================================

class CNN:

    def __init__(
        self,
        architecture="standard",
        seed=SEED
    ):

        if architecture not in (
            "standard",
            "separable"
        ):

            raise ValueError(
                "Invalid architecture"
            )

        self.architecture = architecture

        self.rng = np.random.default_rng(
            seed
        )

        self.parameters = {}

        self.initialize_parameters()


    def he_normal(
        self,
        shape,
        fan_in
    ):

        return self.rng.normal(
            loc=0,
            scale=np.sqrt(2 / fan_in),
            size=shape
        ).astype(np.float32)


    def initialize_parameters(self):

        # First convolution:
        # identical in both architectures.

        self.parameters["conv1_kernel"] = (
            self.he_normal(
                (3, 3, 1, 8),
                fan_in=9
            )
        )

        self.parameters["conv1_bias"] = (
            np.zeros(
                8,
                dtype=np.float32
            )
        )

        configurations = [

            ("conv2", 8, 16),

            ("conv3", 16, 32),
        ]

        for name, ci, co in configurations:

            if self.architecture == "standard":

                self.parameters[
                    f"{name}_kernel"
                ] = self.he_normal(
                    (3, 3, ci, co),
                    fan_in=9 * ci
                )

            else:

                self.parameters[
                    f"{name}_depthwise"
                ] = self.he_normal(
                    (3, 3, ci, 1),
                    fan_in=9
                )

                # Preserve variance approximately
                # across the linear pointwise stage.

                self.parameters[
                    f"{name}_pointwise"
                ] = self.rng.normal(
                    0,
                    np.sqrt(1 / ci),
                    size=(1, 1, ci, co)
                ).astype(np.float32)

            self.parameters[
                f"{name}_bias"
            ] = np.zeros(
                co,
                dtype=np.float32
            )

        # Glorot initialization for linear logits.

        self.parameters["dense_kernel"] = (
            self.rng.normal(
                0,
                np.sqrt(2 / (32 + 3)),
                size=(32, 3)
            ).astype(np.float32)
        )

        self.parameters["dense_bias"] = (
            np.zeros(
                3,
                dtype=np.float32
            )
        )


    @property
    def num_parameters(self):

        return sum(
            array.size
            for array in self.parameters.values()
        )


    @property
    def parameter_memory(self):

        return sum(
            array.nbytes
            for array in self.parameters.values()
        )


    @property
    def quantized_parameter_memory(self):

        return sum(

            array.size * (
                4 if name.endswith("_bias") else 1
            )

            for name, array
            in self.parameters.items()
        )


    @property
    def macs_per_sample(self):

        if self.architecture == "standard":

            return (
                49 * 13 * 9 * 1 * 8
                + 25 * 7 * 9 * 8 * 16
                + 13 * 4 * 9 * 16 * 32
                + 32 * 3
            )

        return (
            49 * 13 * 9 * 1 * 8
            + 25 * 7 * 8 * (9 + 16)
            + 13 * 4 * 16 * (9 + 32)
            + 32 * 3
        )


    def prepare_input(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.ndim == 3:

            inputs = inputs[None, ...]

        if inputs.ndim != 4:

            raise ValueError(
                "Expected HWC or NHWC input"
            )

        if inputs.shape[1:] != INPUT_SHAPE:

            raise ValueError(
                f"Invalid input shape: "
                f"{inputs.shape}"
            )

        if inputs.shape[0] == 0:

            raise ValueError("Empty batch")

        if not np.all(np.isfinite(inputs)):

            raise ValueError(
                "Non-finite input values"
            )

        return inputs


    def convolution_block(
        self,
        inputs,
        name,
        stride
    ):

        bias = self.parameters[
            f"{name}_bias"
        ]

        if (
            name == "conv1"
            or self.architecture == "standard"
        ):

            output = standard_conv2d(
                inputs,
                self.parameters[
                    f"{name}_kernel"
                ],
                bias,
                stride=stride,
                padding="SAME"
            )

        else:

            output = separable_conv2d(
                inputs,
                self.parameters[
                    f"{name}_depthwise"
                ],
                self.parameters[
                    f"{name}_pointwise"
                ],
                bias,
                stride=stride,
                padding="SAME"
            )

        return relu(output)


    def forward(
        self,
        inputs,
        return_intermediates=False
    ):

        inputs = self.prepare_input(
            inputs
        )

        a1 = self.convolution_block(
            inputs,
            "conv1",
            stride=(1, 1)
        )

        a2 = self.convolution_block(
            a1,
            "conv2",
            stride=(2, 2)
        )

        a3 = self.convolution_block(
            a2,
            "conv3",
            stride=(2, 2)
        )

        pooled = global_average_pooling(
            a3
        )

        logits = (
            pooled
            @ self.parameters["dense_kernel"]
            + self.parameters["dense_bias"]
        )

        if return_intermediates:

            intermediates = {

                "input": inputs,

                "conv1": a1,

                "conv2": a2,

                "conv3": a3,

                "gap": pooled,

                "logits": logits,
            }

            return logits, intermediates

        return logits


    def predict_proba(self, inputs):

        logits = self.forward(inputs)

        return softmax(logits)


    def predict(self, inputs):

        logits = self.forward(inputs)

        return np.argmax(
            logits,
            axis=-1
        )


    def save(self, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez(
            path,
            architecture=np.asarray(
                self.architecture
            ),
            **self.parameters
        )


    def load(self, path):

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            architecture = str(
                data["architecture"].item()
            )

            if architecture != self.architecture:

                raise ValueError(
                    "Architecture mismatch"
                )

            loaded = {}

            for name, parameter in (
                self.parameters.items()
            ):

                value = data[name]

                if value.shape != parameter.shape:

                    raise ValueError(
                        f"Shape mismatch: {name}"
                    )

                if value.dtype != np.float32:

                    raise ValueError(
                        f"Invalid dtype: {name}"
                    )

                if not np.all(np.isfinite(value)):

                    raise ValueError(
                        f"Invalid parameter: {name}"
                    )

                loaded[name] = value.copy()

            self.parameters = loaded


# ==========================================
# Dataset loading
# ==========================================

def load_split(split):

    path = NORMALIZED_DIR / f"{split}.npz"

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        X = data["X"]

        y = data["y"]

    assert X.ndim == 4

    assert X.shape[1:] == INPUT_SHAPE

    assert X.dtype == np.float32

    assert y.shape == (len(X),)

    assert np.all(np.isfinite(X))

    assert np.issubdtype(
        y.dtype,
        np.integer
    )

    assert np.all(
        (y >= 0) & (y < NUM_CLASSES)
    )

    return X, y


def load_samples():

    X, y = load_split("train")

    rng = np.random.default_rng(SEED)

    indices = [

        rng.choice(
            np.flatnonzero(y == c)
        )

        for c in range(NUM_CLASSES)
    ]

    return X[indices], y[indices]


# ==========================================
# Basic inference verification
# ==========================================

def verify_network(model, samples):

    print(
        f"\n--- {model.architecture.upper()} "
        f"Network Verification ---"
    )

    logits, activations = model.forward(
        samples,
        return_intermediates=True
    )

    expected_shapes = {

        "input": (3, 49, 13, 1),

        "conv1": (3, 49, 13, 8),

        "conv2": (3, 25, 7, 16),

        "conv3": (3, 13, 4, 32),

        "gap": (3, 32),

        "logits": (3, 3),
    }

    for name, expected in (
        expected_shapes.items()
    ):

        actual = activations[name]

        assert actual.shape == expected

        assert actual.dtype == np.float32

        assert np.all(np.isfinite(actual))

        print(
            f"{name:<8}: "
            f"{str(actual.shape):<20}"
            f"min={actual.min():>9.5f}  "
            f"max={actual.max():>9.5f}"
        )

    for name in (
        "conv1",
        "conv2",
        "conv3"
    ):

        assert np.all(
            activations[name] >= 0
        )

    probabilities = model.predict_proba(
        samples
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(3),
        atol=1e-6
    )

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    np.testing.assert_array_equal(

        model.predict(samples),

        np.argmax(
            probabilities,
            axis=1
        )
    )

    if model.architecture == "standard":

        assert model.num_parameters == 5987

        assert model.macs_per_sample == 487176

        assert (
            model.quantized_parameter_memory
            == 6164
        )

    else:

        assert model.num_parameters == 1083

        assert model.macs_per_sample == 115072

        assert (
            model.quantized_parameter_memory
            == 1260
        )

    print(
        "Trainable parameters:",
        model.num_parameters
    )

    print(
        "MACs per sample:",
        model.macs_per_sample
    )

    print(
        "FP32 parameter bytes:",
        model.parameter_memory
    )

    print(
        "Estimated INT8 parameter bytes:",
        model.quantized_parameter_memory
    )

    print("Network verification passed!")

    return activations


# ==========================================
# Batch independence
# ==========================================

def verify_batch_processing(model, samples):

    print("\n--- Batch Processing ---")

    batched = model.forward(samples)

    independent = np.concatenate(

        [
            model.forward(sample)
            for sample in samples
        ],

        axis=0
    )

    np.testing.assert_allclose(
        batched,
        independent,
        atol=1e-5,
        rtol=1e-5
    )

    difference = np.max(
        np.abs(batched - independent)
    )

    print("Maximum difference:", difference)

    print("Batch processing passed!")


# ==========================================
# Zero-input and zero-weight verification
# ==========================================

def verify_special_cases(model):

    print("\n--- Special Cases ---")

    zeros = np.zeros(
        (2, *INPUT_SHAPE),
        dtype=np.float32
    )

    logits = model.forward(zeros)

    np.testing.assert_allclose(
        logits,
        0,
        atol=1e-7
    )

    probabilities = model.predict_proba(
        zeros
    )

    np.testing.assert_allclose(
        probabilities,
        np.full(
            (2, 3),
            1 / 3,
            dtype=np.float32
        ),
        atol=1e-7
    )

    print("Zero-input verification passed!")

    zero_model = CNN(
        architecture=model.architecture
    )

    for parameter in (
        zero_model.parameters.values()
    ):

        parameter.fill(0)

    zero_model.parameters[
        "dense_bias"
    ][:] = [1, 2, 3]

    rng = np.random.default_rng(SEED)

    inputs = rng.normal(
        size=(2, *INPUT_SHAPE)
    ).astype(np.float32)

    expected = np.array(
        [
            [1, 2, 3],
            [1, 2, 3]
        ],
        dtype=np.float32
    )

    np.testing.assert_allclose(
        zero_model.forward(inputs),
        expected,
        atol=1e-7
    )

    print("Bias-only verification passed!")


# ==========================================
# Save/load verification
# ==========================================

def verify_serialization(model, samples):

    print("\n--- Model Serialization ---")

    path = (
        MODEL_DIR
        / f"{model.architecture}_untrained.npz"
    )

    model.save(path)

    restored = CNN(
        architecture=model.architecture,
        seed=123
    )

    restored.load(path)

    for name in model.parameters:

        np.testing.assert_array_equal(

            model.parameters[name],

            restored.parameters[name]
        )

    original = model.forward(samples)

    recovered = restored.forward(samples)

    np.testing.assert_array_equal(
        original,
        recovered
    )

    print("Saved:", path)

    print(
        "Model file size:",
        path.stat().st_size,
        "bytes"
    )

    print(
        "Maximum output difference:",
        np.max(
            np.abs(original - recovered)
        )
    )

    print("Serialization passed!")


# ==========================================
# Real MFCC inference
# ==========================================

def real_sample_inference(
    model,
    samples,
    labels
):

    print("\n--- Real MFCC Inference ---")

    logits = model.forward(samples)

    probabilities = softmax(logits)

    predictions = np.argmax(
        logits,
        axis=1
    )

    for i, label in enumerate(labels):

        print(
            f"\nActual class: "
            f"{CLASS_NAMES[label]}"
        )

        print(
            "Logits:",
            np.round(logits[i], 6)
        )

        print(
            "Probabilities:",
            np.round(probabilities[i], 6)
        )

        print(
            "Predicted class:",
            CLASS_NAMES[predictions[i]]
        )

    return probabilities


# ==========================================
# Validation dataset evaluation
# ==========================================

def evaluate(model, X, y, batch_size=32):

    outputs = []

    for start in range(
        0,
        len(X),
        batch_size
    ):

        batch = X[
            start:start + batch_size
        ]

        outputs.append(
            model.forward(batch)
        )

    logits = np.concatenate(
        outputs,
        axis=0
    )

    probabilities = softmax(logits)

    predictions = np.argmax(
        logits,
        axis=1
    )

    loss = float(
        sparse_cross_entropy(
            logits,
            y
        )
    )

    accuracy = float(
        np.mean(predictions == y)
    )

    macro_f1 = float(
        f1_score(
            y,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2]
    )

    print("\n--- Untrained Validation Results ---")

    print("Samples:", len(X))

    print(f"Loss: {loss:.8f}")

    print(f"Accuracy: {100 * accuracy:.4f}%")

    print(f"Macro F1: {macro_f1:.8f}")

    print(
        "Mean probabilities:",
        np.mean(probabilities, axis=0)
    )

    print(
        "Prediction counts:",
        np.bincount(
            predictions,
            minlength=NUM_CLASSES
        )
    )

    print("\nConfusion matrix:")

    print(matrix)

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return {

        "samples": len(X),

        "loss": loss,

        "accuracy": accuracy,

        "macro_f1": macro_f1,

        "confusion_matrix": matrix.tolist(),

        "prediction_counts": np.bincount(
            predictions,
            minlength=NUM_CLASSES
        ).tolist(),
    }


# ==========================================
# Performance benchmark
# ==========================================

def benchmark(model, X):

    print("\n--- Inference Benchmark ---")

    results = {}

    for batch_size in (1, 8, 32):

        inputs = X[:batch_size]

        for _ in range(10):

            model.forward(inputs)

        times = []

        for _ in range(100):

            start = time.perf_counter_ns()

            model.forward(inputs)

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

        per_sample = median / batch_size

        throughput = (
            batch_size * 1e6 / median
        )

        results[str(batch_size)] = {

            "median_us": median,

            "p95_us": p95,

            "amortized_us": per_sample,

            "throughput_samples_per_second":
                throughput,
        }

        print(f"\nBatch size: {batch_size}")

        print(
            f"Median: {median:.3f} us"
        )

        print(
            f"P95: {p95:.3f} us"
        )

        print(
            f"Amortized latency: "
            f"{per_sample:.3f} us"
        )

        print(
            f"Throughput: "
            f"{throughput:.2f} samples/s"
        )

    return results


# ==========================================
# Visualization
# ==========================================

def plot_activations(
    standard,
    separable
):

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(15, 10),
        constrained_layout=True
    )

    names = [
        "conv1",
        "conv2",
        "conv3"
    ]

    for row, name in enumerate(names):

        tensors = [

            standard[name][0, :, :, 0],

            standard[name][0, :, :, 1],

            separable[name][0, :, :, 0],

            separable[name][0, :, :, 1],
        ]

        titles = [

            "CNN channel 0",

            "CNN channel 1",

            "DS-CNN channel 0",

            "DS-CNN channel 1",
        ]

        vmax = max(
            float(t.max())
            for t in tensors
        )

        vmax = max(vmax, 1e-8)

        for col, tensor in enumerate(tensors):

            image = axes[row, col].imshow(
                tensor.T,
                origin="lower",
                aspect="auto",
                cmap="viridis",
                vmin=0,
                vmax=vmax
            )

            axes[row, col].set_title(
                f"{name}: {titles[col]}"
            )

            axes[row, col].set_xlabel(
                "Temporal position"
            )

            axes[row, col].set_ylabel(
                "Coefficient-axis position"
            )

            fig.colorbar(
                image,
                ax=axes[row, col],
                shrink=0.8
            )

    fig.suptitle(
        "Untrained CNN Intermediate Activations"
    )

    path = (
        RESULT_DIR
        / "cnn_inference_activations.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


def plot_probabilities(probabilities):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4),
        constrained_layout=True
    )

    positions = np.arange(3)

    width = 0.35

    for i, ax in enumerate(axes):

        ax.bar(
            positions - width / 2,
            probabilities["standard"][i],
            width,
            label="CNN"
        )

        ax.bar(
            positions + width / 2,
            probabilities["separable"][i],
            width,
            label="DS-CNN"
        )

        ax.set_xticks(
            positions,
            CLASS_NAMES
        )

        ax.set_ylim(0, 1)

        ax.set_title(
            f"Actual: {CLASS_NAMES[i]}"
        )

        ax.set_ylabel("Probability")

        ax.legend()

    fig.suptitle(
        "Untrained Classification Probabilities"
    )

    path = (
        RESULT_DIR
        / "cnn_inference_probabilities.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


def plot_confusion_matrices(results):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 5),
        constrained_layout=True
    )

    for ax, architecture in zip(
        axes,
        ("standard", "separable")
    ):

        matrix = np.asarray(
            results[architecture][
                "validation"
            ][
                "confusion_matrix"
            ]
        )

        normalized = (
            matrix
            / np.maximum(
                matrix.sum(
                    axis=1,
                    keepdims=True
                ),
                1
            )
        )

        image = ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(3):

            for j in range(3):

                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]}\n"
                    f"{normalized[i, j]:.1%}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if normalized[i, j] > 0.5
                        else "black"
                    )
                )

        ax.set_xticks(
            range(3),
            CLASS_NAMES
        )

        ax.set_yticks(
            range(3),
            CLASS_NAMES
        )

        ax.set_xlabel("Predicted class")

        ax.set_ylabel("Actual class")

        ax.set_title(
            architecture.upper()
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8
        )

    fig.suptitle(
        "Untrained Validation Confusion Matrices"
    )

    path = (
        RESULT_DIR
        / "cnn_inference_confusion_matrices.png"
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

    print("Complete NumPy CNN Inference")
    print("============================")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples, labels = load_samples()

    X_val, y_val = load_split(
        "validation"
    )

    print("\nDataset verification")

    print(
        "Selected samples:",
        samples.shape
    )

    print(
        "Validation features:",
        X_val.shape
    )

    print(
        "Validation labels:",
        y_val.shape
    )

    results = {}

    activations = {}

    probabilities = {}

    for architecture in (
        "standard",
        "separable"
    ):

        print("\n" + "=" * 50)

        print(
            "Architecture:",
            architecture.upper()
        )

        print("=" * 50)

        model = CNN(
            architecture=architecture
        )

        activations[architecture] = (
            verify_network(
                model,
                samples
            )
        )

        verify_batch_processing(
            model,
            samples
        )

        verify_special_cases(model)

        verify_serialization(
            model,
            samples
        )

        probabilities[architecture] = (
            real_sample_inference(
                model,
                samples,
                labels
            )
        )

        validation = evaluate(
            model,
            X_val,
            y_val
        )

        timings = benchmark(
            model,
            X_val
        )

        results[architecture] = {

            "trained": False,

            "parameters":
                model.num_parameters,

            "macs_per_sample":
                model.macs_per_sample,

            "fp32_parameter_bytes":
                model.parameter_memory,

            "estimated_int8_parameter_bytes":
                model.quantized_parameter_memory,

            "validation": validation,

            "benchmark": timings,
        }

    # Both architectures must have identical
    # first-layer weights and activations.

    np.testing.assert_array_equal(

        activations["standard"]["conv1"],

        activations["separable"]["conv1"]
    )

    print(
        "\nShared first-layer verification passed!"
    )

    print("\n--- Overall Comparison ---")

    print(
        f"{'Metric':<32}"
        f"{'CNN':>15}"
        f"{'DS-CNN':>15}"
    )

    print("-" * 62)

    metrics = [

        "parameters",

        "macs_per_sample",

        "fp32_parameter_bytes",

        "estimated_int8_parameter_bytes",
    ]

    for key in metrics:

        print(
            f"{key:<32}"
            f"{results['standard'][key]:>15,}"
            f"{results['separable'][key]:>15,}"
        )

    cnn_latency = results[
        "standard"
    ][
        "benchmark"
    ][
        "1"
    ][
        "median_us"
    ]

    ds_latency = results[
        "separable"
    ][
        "benchmark"
    ][
        "1"
    ][
        "median_us"
    ]

    print(
        f"\nCNN batch-1 latency: "
        f"{cnn_latency:.3f} us"
    )

    print(
        f"DS-CNN batch-1 latency: "
        f"{ds_latency:.3f} us"
    )

    print(
        f"DS-CNN measured speedup: "
        f"{cnn_latency / ds_latency:.2f}x"
    )

    report = {

        "seed": SEED,

        "input_shape": INPUT_SHAPE,

        "class_names": CLASS_NAMES,

        "trained": False,

        "test_dataset_used": False,

        "architectures": results,
    }

    path = (
        RESULT_DIR
        / "cnn_inference_results.json"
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

    plot_activations(

        activations["standard"],

        activations["separable"]
    )

    plot_probabilities(
        probabilities
    )

    plot_confusion_matrices(
        results
    )

    print(
        "\nAll complete CNN inference "
        "tests passed!"
    )

    plt.show()


if __name__ == "__main__":

    main()
