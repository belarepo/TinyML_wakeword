
import json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from scripts.project_paths import RESULTS_DIR

from scripts.training.model_config import (
    ARCHITECTURES,
    profile_architecture,
)

SEED = 42
EPSILON = 1e-3
MOMENTUM = 0.99

OUTPUT_DIR = (
    RESULTS_DIR / "architecture_design"
)


# ==========================================
# NumPy batch normalization
# ==========================================

class BatchNormalization:

    def __init__(
        self,
        channels,
        momentum=MOMENTUM,
        epsilon=EPSILON,
    ):

        if channels <= 0:
            raise ValueError("Invalid channel count")

        if not 0 <= momentum < 1:
            raise ValueError("Invalid momentum")

        if epsilon <= 0:
            raise ValueError("Invalid epsilon")

        self.channels = channels
        self.momentum = momentum
        self.epsilon = epsilon

        self.gamma = np.ones(
            channels,
            dtype=np.float32,
        )

        self.beta = np.zeros(
            channels,
            dtype=np.float32,
        )

        self.moving_mean = np.zeros(
            channels,
            dtype=np.float32,
        )

        self.moving_variance = np.ones(
            channels,
            dtype=np.float32,
        )

    def forward(self, inputs, training=False):

        inputs = np.asarray(
            inputs,
            dtype=np.float32,
        )

        if inputs.ndim < 2:
            raise ValueError("Invalid input dimensions")

        if inputs.shape[-1] != self.channels:
            raise ValueError("Channel mismatch")

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Non-finite inputs")

        axes = tuple(
            range(inputs.ndim - 1)
        )

        if training:

            mean = np.mean(
                inputs,
                axis=axes,
            )

            variance = np.var(
                inputs,
                axis=axes,
            )

            self.moving_mean *= self.momentum

            self.moving_mean += (
                (1 - self.momentum) * mean
            )

            self.moving_variance *= self.momentum

            self.moving_variance += (
                (1 - self.momentum) * variance
            )

        else:

            mean = self.moving_mean
            variance = self.moving_variance

        normalized = (
            (inputs - mean)
            / np.sqrt(variance + self.epsilon)
        )

        return (
            normalized * self.gamma
            + self.beta
        )

    @property
    def trainable_parameters(self):

        return 2 * self.channels

    @property
    def non_trainable_parameters(self):

        return 2 * self.channels


# ==========================================
# Batch normalization folding
# ==========================================

def fold_batch_normalization(
    weights,
    biases,
    normalization,
):

    weights = np.asarray(
        weights,
        dtype=np.float32,
    )

    channels = weights.shape[-1]

    if channels != normalization.channels:
        raise ValueError("Channel mismatch")

    if biases is None:

        biases = np.zeros(
            channels,
            dtype=np.float32,
        )

    biases = np.asarray(
        biases,
        dtype=np.float32,
    )

    if biases.shape != (channels,):
        raise ValueError("Invalid bias shape")

    scale = (
        normalization.gamma
        / np.sqrt(
            normalization.moving_variance
            + normalization.epsilon
        )
    )

    folded_weights = weights * scale

    folded_biases = (
        scale
        * (
            biases
            - normalization.moving_mean
        )
        + normalization.beta
    )

    return (
        folded_weights.astype(np.float32),
        folded_biases.astype(np.float32),
    )


# ==========================================
# NumPy inverted dropout
# ==========================================

def dropout(
    inputs,
    rate,
    training=False,
    rng=None,
):

    inputs = np.asarray(
        inputs,
        dtype=np.float32,
    )

    if not 0 <= rate < 1:
        raise ValueError("Invalid dropout rate")

    if not training or rate == 0:

        return inputs.copy()

    if rng is None:

        rng = np.random.default_rng()

    mask = (
        rng.random(inputs.shape) >= rate
    ).astype(np.float32)

    return (
        inputs * mask
        / np.float32(1 - rate)
    )


# ==========================================
# Weight regularization
# ==========================================

def l1_penalty(weights, coefficient):

    weights = np.asarray(
        weights,
        dtype=np.float32,
    )

    return coefficient * np.sum(
        np.abs(weights)
    )


def l2_penalty(weights, coefficient):

    weights = np.asarray(
        weights,
        dtype=np.float32,
    )

    return coefficient * np.sum(
        weights ** 2
    )


def l1_gradient(weights, coefficient):

    return coefficient * np.sign(weights)


def l2_gradient(weights, coefficient):

    return 2 * coefficient * weights


# ==========================================
# Manual batch normalization verification
# ==========================================

def verify_manual_normalization():

    print("\n--- Manual Batch Normalization ---")

    inputs = np.array(
        [[2], [4], [6], [8], [10]],
        dtype=np.float32,
    )

    normalization = BatchNormalization(1)

    output = normalization.forward(
        inputs,
        training=True,
    )

    expected = (
        (inputs - 6)
        / np.sqrt(8 + EPSILON)
    )

    assert np.allclose(
        output,
        expected,
        atol=1e-6,
    )

    assert np.allclose(
        normalization.moving_mean,
        [0.06],
        atol=1e-6,
    )

    assert np.allclose(
        normalization.moving_variance,
        [1.07],
        atol=1e-6,
    )

    print("Input:", inputs.ravel())
    print("Input mean:", inputs.mean())
    print("Input variance:", inputs.var())

    print("Normalized:", output.ravel())

    print("Output mean:", output.mean())
    print("Output variance:", output.var())

    print(
        "Moving mean:",
        normalization.moving_mean,
    )

    print(
        "Moving variance:",
        normalization.moving_variance,
    )

    print("Manual verification passed!")


# ==========================================
# TensorFlow batch normalization comparison
# ==========================================

def verify_tensorflow_normalization():

    print("\n--- TensorFlow BN Verification ---")

    rng = np.random.default_rng(SEED)

    maximum_training_difference = 0.0

    maximum_inference_difference = 0.0

    maximum_statistics_difference = 0.0

    cases = 0

    for shape in (
        (32, 16),
        (8, 49, 13, 8),
        (8, 25, 7, 16),
        (8, 13, 4, 32),
    ):

        channels = shape[-1]

        numpy_bn = BatchNormalization(
            channels
        )

        keras_bn = (
            tf.keras.layers.BatchNormalization(
                momentum=MOMENTUM,
                epsilon=EPSILON,
            )
        )

        keras_bn.build(shape)

        numpy_bn.gamma[:] = rng.uniform(
            0.5,
            1.5,
            channels,
        )

        numpy_bn.beta[:] = rng.normal(
            0,
            0.3,
            channels,
        )

        keras_bn.set_weights([
            numpy_bn.gamma,
            numpy_bn.beta,
            numpy_bn.moving_mean,
            numpy_bn.moving_variance,
        ])

        for step in range(10):

            inputs = rng.normal(
                loc=step * 0.2,
                scale=1 + step * 0.1,
                size=shape,
            ).astype(np.float32)

            numpy_output = numpy_bn.forward(
                inputs,
                training=True,
            )

            keras_output = keras_bn(
                inputs,
                training=True,
            ).numpy()

            difference = np.max(
                np.abs(
                    numpy_output
                    - keras_output
                )
            )

            maximum_training_difference = max(
                maximum_training_difference,
                float(difference),
            )

            assert np.allclose(
                numpy_output,
                keras_output,
                atol=1e-5,
                rtol=1e-5,
            )

            cases += 1

        mean_difference = np.max(
            np.abs(
                numpy_bn.moving_mean
                - keras_bn.moving_mean.numpy()
            )
        )

        variance_difference = np.max(
            np.abs(
                numpy_bn.moving_variance
                - keras_bn.moving_variance.numpy()
            )
        )

        maximum_statistics_difference = max(
            maximum_statistics_difference,
            float(mean_difference),
            float(variance_difference),
        )

        assert np.allclose(
            numpy_bn.moving_mean,
            keras_bn.moving_mean.numpy(),
            atol=1e-5,
        )

        assert np.allclose(
            numpy_bn.moving_variance,
            keras_bn.moving_variance.numpy(),
            atol=1e-5,
        )

        inference_shape = (
            1,
            *shape[1:],
        )

        inputs = rng.normal(
            size=inference_shape
        ).astype(np.float32)

        previous_mean = (
            numpy_bn.moving_mean.copy()
        )

        previous_variance = (
            numpy_bn.moving_variance.copy()
        )

        numpy_output = numpy_bn.forward(
            inputs,
            training=False,
        )

        keras_output = keras_bn(
            inputs,
            training=False,
        ).numpy()

        difference = np.max(
            np.abs(
                numpy_output
                - keras_output
            )
        )

        maximum_inference_difference = max(
            maximum_inference_difference,
            float(difference),
        )

        assert np.allclose(
            numpy_output,
            keras_output,
            atol=1e-5,
            rtol=1e-5,
        )

        assert np.array_equal(
            previous_mean,
            numpy_bn.moving_mean,
        )

        assert np.array_equal(
            previous_variance,
            numpy_bn.moving_variance,
        )

    print("Training cases:", cases)

    print(
        "Maximum training difference:",
        maximum_training_difference,
    )

    print(
        "Maximum inference difference:",
        maximum_inference_difference,
    )

    print(
        "Maximum statistics difference:",
        maximum_statistics_difference,
    )

    print("TensorFlow BN verification passed!")

    return {
        "training_cases": cases,
        "maximum_training_difference":
            maximum_training_difference,
        "maximum_inference_difference":
            maximum_inference_difference,
        "maximum_statistics_difference":
            maximum_statistics_difference,
    }


# ==========================================
# Random inference-time BN parameters
# ==========================================

def create_normalization(channels, rng):

    normalization = BatchNormalization(
        channels
    )

    normalization.gamma[:] = rng.uniform(
        -1.5,
        1.5,
        channels,
    )

    normalization.beta[:] = rng.normal(
        0,
        0.3,
        channels,
    )

    normalization.moving_mean[:] = rng.normal(
        0,
        0.5,
        channels,
    )

    normalization.moving_variance[:] = (
        rng.uniform(
            0.2,
            2.0,
            channels,
        )
    )

    return normalization


# ==========================================
# Standard convolution folding verification
# ==========================================

def verify_standard_folding():

    print("\n--- Standard Conv-BN Folding ---")

    rng = np.random.default_rng(SEED)

    maximum_difference = 0.0

    cases = 0

    for input_channels in (1, 8, 16):

        for output_channels in (8, 16, 32):

            for stride in (1, 2):

                for use_bias in (False, True):

                    inputs = rng.normal(
                        size=(
                            2,
                            25,
                            7,
                            input_channels,
                        )
                    ).astype(np.float32)

                    weights = rng.normal(
                        0,
                        0.1,
                        size=(
                            3,
                            3,
                            input_channels,
                            output_channels,
                        ),
                    ).astype(np.float32)

                    biases = (
                        rng.normal(
                            0,
                            0.1,
                            output_channels,
                        ).astype(np.float32)
                        if use_bias
                        else None
                    )

                    normalization = (
                        create_normalization(
                            output_channels,
                            rng,
                        )
                    )

                    original = tf.nn.conv2d(
                        inputs,
                        weights,
                        strides=[
                            1,
                            stride,
                            stride,
                            1,
                        ],
                        padding="SAME",
                    ).numpy()

                    if biases is not None:

                        original += biases

                    expected = (
                        normalization.forward(
                            original,
                            training=False,
                        )
                    )

                    folded_weights, folded_biases = (
                        fold_batch_normalization(
                            weights,
                            biases,
                            normalization,
                        )
                    )

                    actual = tf.nn.conv2d(
                        inputs,
                        folded_weights,
                        strides=[
                            1,
                            stride,
                            stride,
                            1,
                        ],
                        padding="SAME",
                    ).numpy()

                    actual += folded_biases

                    difference = np.max(
                        np.abs(expected - actual)
                    )

                    maximum_difference = max(
                        maximum_difference,
                        float(difference),
                    )

                    assert np.allclose(
                        expected,
                        actual,
                        atol=1e-5,
                        rtol=1e-5,
                    )

                    assert np.allclose(
                        np.maximum(expected, 0),
                        np.maximum(actual, 0),
                        atol=1e-5,
                        rtol=1e-5,
                    )

                    cases += 1

    print("Test cases:", cases)

    print(
        "Maximum folding difference:",
        maximum_difference,
    )

    print("Standard folding passed!")

    return {
        "cases": cases,
        "maximum_difference":
            maximum_difference,
    }


# ==========================================
# Separable convolution folding verification
# ==========================================

def verify_separable_folding():

    print("\n--- Separable Conv-BN Folding ---")

    rng = np.random.default_rng(SEED)

    maximum_difference = 0.0

    cases = 0

    for input_channels in (8, 16, 32):

        for output_channels in (16, 32):

            for stride in (1, 2):

                for multiplier in (1, 2):

                    inputs = rng.normal(
                        size=(
                            2,
                            25,
                            7,
                            input_channels,
                        )
                    ).astype(np.float32)

                    depthwise_weights = rng.normal(
                        0,
                        0.2,
                        size=(
                            3,
                            3,
                            input_channels,
                            multiplier,
                        ),
                    ).astype(np.float32)

                    pointwise_weights = rng.normal(
                        0,
                        0.2,
                        size=(
                            1,
                            1,
                            input_channels
                            * multiplier,
                            output_channels,
                        ),
                    ).astype(np.float32)

                    normalization = (
                        create_normalization(
                            output_channels,
                            rng,
                        )
                    )

                    original = (
                        tf.nn.separable_conv2d(
                            inputs,
                            depthwise_weights,
                            pointwise_weights,
                            strides=[
                                1,
                                stride,
                                stride,
                                1,
                            ],
                            padding="SAME",
                        ).numpy()
                    )

                    expected = (
                        normalization.forward(
                            original,
                            training=False,
                        )
                    )

                    folded_weights, folded_biases = (
                        fold_batch_normalization(
                            pointwise_weights,
                            None,
                            normalization,
                        )
                    )

                    actual = (
                        tf.nn.separable_conv2d(
                            inputs,
                            depthwise_weights,
                            folded_weights,
                            strides=[
                                1,
                                stride,
                                stride,
                                1,
                            ],
                            padding="SAME",
                        ).numpy()
                    )

                    actual += folded_biases

                    difference = np.max(
                        np.abs(expected - actual)
                    )

                    maximum_difference = max(
                        maximum_difference,
                        float(difference),
                    )

                    assert np.allclose(
                        expected,
                        actual,
                        atol=1e-5,
                        rtol=1e-5,
                    )

                    assert np.allclose(
                        np.maximum(expected, 0),
                        np.maximum(actual, 0),
                        atol=1e-5,
                        rtol=1e-5,
                    )

                    cases += 1

    print("Test cases:", cases)

    print(
        "Maximum folding difference:",
        maximum_difference,
    )

    print("Separable folding passed!")

    return {
        "cases": cases,
        "maximum_difference":
            maximum_difference,
    }


# ==========================================
# Dropout statistical verification
# ==========================================

def verify_dropout():

    print("\n--- Dropout Verification ---")

    rng = np.random.default_rng(SEED)

    inputs = np.ones(
        200000,
        dtype=np.float32,
    )

    results = []

    for rate in (
        0.0,
        0.1,
        0.2,
        0.3,
        0.5,
    ):

        output = dropout(
            inputs,
            rate,
            training=True,
            rng=rng,
        )

        observed_rate = float(
            np.mean(output == 0)
        )

        observed_mean = float(
            output.mean()
        )

        observed_variance = float(
            output.var()
        )

        expected_variance = (
            rate / (1 - rate)
        )

        assert abs(
            observed_rate - rate
        ) < 0.005

        assert abs(
            observed_mean - 1
        ) < 0.01

        assert abs(
            observed_variance
            - expected_variance
        ) < 0.02

        inference = dropout(
            inputs,
            rate,
            training=False,
        )

        assert np.array_equal(
            inference,
            inputs,
        )

        keras_dropout = tf.keras.layers.Dropout(
            rate,
            seed=SEED,
        )

        keras_output = keras_dropout(
            inputs,
            training=True,
        ).numpy()

        keras_rate = float(
            np.mean(keras_output == 0)
        )

        assert abs(
            keras_rate - rate
        ) < 0.005

        assert abs(
            float(keras_output.mean()) - 1
        ) < 0.01

        assert np.array_equal(
            keras_dropout(
                inputs,
                training=False,
            ).numpy(),
            inputs,
        )

        print(f"\nDropout rate: {rate:.2f}")

        print(
            "Observed zero fraction:",
            observed_rate,
        )

        print(
            "Output mean:",
            observed_mean,
        )

        print(
            "Output variance:",
            observed_variance,
        )

        print(
            "Expected variance:",
            expected_variance,
        )

        results.append({
            "rate": rate,
            "observed_rate": observed_rate,
            "mean": observed_mean,
            "variance": observed_variance,
            "expected_variance":
                expected_variance,
            "keras_observed_rate":
                keras_rate,
        })

    print("\nDropout verification passed!")

    return results


# ==========================================
# Regularization verification
# ==========================================

def verify_regularization():

    print("\n--- Weight Regularization ---")

    weights = np.array(
        [-2, -1, 0, 1, 2],
        dtype=np.float32,
    )

    coefficient = 0.01

    l1 = l1_penalty(
        weights,
        coefficient,
    )

    l2 = l2_penalty(
        weights,
        coefficient,
    )

    assert np.isclose(l1, 0.06)
    assert np.isclose(l2, 0.10)

    tensorflow_weights = tf.Variable(
        weights
    )

    with tf.GradientTape(
        persistent=True
    ) as tape:

        tf_l1 = tf.keras.regularizers.L1(
            coefficient
        )(tensorflow_weights)

        tf_l2 = tf.keras.regularizers.L2(
            coefficient
        )(tensorflow_weights)

    tf_l1_gradient = tape.gradient(
        tf_l1,
        tensorflow_weights,
    ).numpy()

    tf_l2_gradient = tape.gradient(
        tf_l2,
        tensorflow_weights,
    ).numpy()

    del tape

    assert np.isclose(
        l1,
        tf_l1.numpy(),
    )

    assert np.isclose(
        l2,
        tf_l2.numpy(),
    )

    assert np.allclose(
        l1_gradient(
            weights,
            coefficient,
        ),
        tf_l1_gradient,
    )

    assert np.allclose(
        l2_gradient(
            weights,
            coefficient,
        ),
        tf_l2_gradient,
    )

    print("Weights:", weights)

    print("Coefficient:", coefficient)

    print("L1 penalty:", l1)
    print("L2 penalty:", l2)

    print("L1 gradient:", tf_l1_gradient)
    print("L2 gradient:", tf_l2_gradient)

    print("Regularization verification passed!")

    return {
        "l1_penalty": float(l1),
        "l2_penalty": float(l2),
        "coefficient": coefficient,
    }


# ==========================================
# Architecture parameter overhead
# ==========================================

def analyze_architectures():

    print("\n--- BN Architecture Overhead ---")

    print(
        f"{'ID':<5}"
        f"{'Original':>12}"
        f"{'Trainable':>12}"
        f"{'Total':>12}"
        f"{'Folded':>12}"
    )

    results = {}

    for identifier, config in ARCHITECTURES.items():

        if config.family != "cnn":

            continue

        original = profile_architecture(
            config
        )["parameters"]

        channels = sum(
            spec.filters
            for spec in config.convolutions
        )

        trainable = original + channels

        non_trainable = 2 * channels

        total = trainable + non_trainable

        # Temporary Keras reference model.

        inputs = tf.keras.Input(
            shape=(49, 13, 1)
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
                use_bias=False,
            )(x)

            x = tf.keras.layers.BatchNormalization(
                momentum=MOMENTUM,
                epsilon=EPSILON,
            )(x)

            x = tf.keras.layers.ReLU()(x)

        x = (
            tf.keras.layers.GlobalAveragePooling2D()
        )(x)

        outputs = tf.keras.layers.Dense(3)(x)

        model = tf.keras.Model(
            inputs,
            outputs,
        )

        keras_trainable = sum(
            int(np.prod(w.shape))
            for w in model.trainable_weights
        )

        keras_non_trainable = sum(
            int(np.prod(w.shape))
            for w in model.non_trainable_weights
        )

        assert keras_trainable == trainable

        assert (
            keras_non_trainable
            == non_trainable
        )

        assert model.count_params() == total

        print(
            f"{identifier:<5}"
            f"{original:>12,}"
            f"{trainable:>12,}"
            f"{total:>12,}"
            f"{original:>12,}"
        )

        results[identifier] = {
            "original_parameters": original,
            "trainable_parameters": trainable,
            "non_trainable_parameters":
                non_trainable,
            "total_parameters": total,
            "expected_folded_parameters":
                original,
        }

    print("Architecture overhead verified!")

    return results


# ==========================================
# Visualization
# ==========================================

def plot_results(dropout_results, architectures):

    rng = np.random.default_rng(SEED)

    inputs = rng.normal(
        loc=3,
        scale=2,
        size=(10000, 1),
    ).astype(np.float32)

    normalization = BatchNormalization(1)

    normalized = normalization.forward(
        inputs,
        training=True,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        constrained_layout=True,
    )

    axes[0].hist(
        inputs.ravel(),
        bins=60,
        density=True,
        alpha=0.8,
    )

    axes[0].set_title("Before BN")

    axes[1].hist(
        normalized.ravel(),
        bins=60,
        density=True,
        alpha=0.8,
    )

    axes[1].set_title("After BN")

    for ax in axes:

        ax.set_xlabel("Activation")
        ax.set_ylabel("Density")
        ax.set_xlim(-6, 12)
        ax.grid(alpha=0.2)

    path = (
        OUTPUT_DIR
        / "batch_normalization_distribution.png"
    )

    fig.savefig(path, dpi=180)

    print("Saved:", path)

    # Dropout statistics.

    rates = [
        r["rate"]
        for r in dropout_results
    ]

    observed = [
        r["observed_rate"]
        for r in dropout_results
    ]

    means = [
        r["mean"]
        for r in dropout_results
    ]

    variances = [
        r["variance"]
        for r in dropout_results
    ]

    expected_variances = [
        r["expected_variance"]
        for r in dropout_results
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4),
        constrained_layout=True,
    )

    axes[0].plot(
        rates,
        rates,
        "--",
        label="Expected",
    )

    axes[0].plot(
        rates,
        observed,
        "o-",
        label="Observed",
    )

    axes[0].set_title("Zero activation fraction")

    axes[1].plot(
        rates,
        means,
        "o-",
        label="Observed",
    )

    axes[1].axhline(
        1,
        linestyle="--",
        label="Expected",
    )

    axes[1].set_ylim(0.98, 1.02)

    axes[1].set_title("Output mean")

    axes[2].plot(
        rates,
        expected_variances,
        "--",
        label="Expected",
    )

    axes[2].plot(
        rates,
        variances,
        "o-",
        label="Observed",
    )

    axes[2].set_title("Output variance")

    for ax in axes:

        ax.set_xlabel("Dropout probability")
        ax.legend()
        ax.grid(alpha=0.2)

    path = OUTPUT_DIR / "dropout_statistics.png"

    fig.savefig(path, dpi=180)

    print("Saved:", path)

    # Regularization penalties.

    weights = np.linspace(
        -3,
        3,
        301,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        constrained_layout=True,
    )

    coefficient = 0.01

    axes[0].plot(
        weights,
        coefficient * np.abs(weights),
        label="L1",
    )

    axes[0].plot(
        weights,
        coefficient * weights ** 2,
        label="L2",
    )

    axes[0].set_title("Regularization penalties")

    axes[1].plot(
        weights,
        l1_gradient(weights, coefficient),
        label="L1",
    )

    axes[1].plot(
        weights,
        l2_gradient(weights, coefficient),
        label="L2",
    )

    axes[1].set_title("Regularization gradients")

    for ax in axes:

        ax.set_xlabel("Weight")
        ax.legend()
        ax.grid(alpha=0.2)

    path = (
        OUTPUT_DIR
        / "regularization_penalties.png"
    )

    fig.savefig(path, dpi=180)

    print("Saved:", path)

    # Architecture overhead.

    identifiers = list(architectures)

    original = [
        architectures[i]["original_parameters"]
        for i in identifiers
    ]

    trainable = [
        architectures[i]["trainable_parameters"]
        for i in identifiers
    ]

    total = [
        architectures[i]["total_parameters"]
        for i in identifiers
    ]

    positions = np.arange(
        len(identifiers)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(10, 5),
        constrained_layout=True,
    )

    ax.bar(
        positions - width,
        original,
        width,
        label="Original / expected folded",
    )

    ax.bar(
        positions,
        trainable,
        width,
        label="Trainable with BN",
    )

    ax.bar(
        positions + width,
        total,
        width,
        label="Total with BN",
    )

    ax.set_xticks(
        positions,
        identifiers,
    )

    ax.set_ylabel("Parameters")

    ax.set_title(
        "Batch Normalization Parameter Overhead"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    path = (
        OUTPUT_DIR
        / "batch_normalization_overhead.png"
    )

    fig.savefig(path, dpi=180)

    print("Saved:", path)


# ==========================================
# Main experiment
# ==========================================

def main():

    print("Normalization and Regularization")
    print("================================")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tf.keras.utils.set_random_seed(SEED)

    verify_manual_normalization()

    normalization = (
        verify_tensorflow_normalization()
    )

    standard_folding = (
        verify_standard_folding()
    )

    separable_folding = (
        verify_separable_folding()
    )

    dropout_results = verify_dropout()

    regularization = verify_regularization()

    architectures = analyze_architectures()

    report = {
        "seed": SEED,
        "epsilon": EPSILON,
        "momentum": MOMENTUM,
        "normalization": normalization,
        "standard_folding": standard_folding,
        "separable_folding": separable_folding,
        "dropout": dropout_results,
        "regularization": regularization,
        "architecture_overhead": architectures,
        "models_trained": False,
        "hardware_measured": False,
        "tflite_conversion_verified": False,
    }

    path = (
        OUTPUT_DIR
        / "normalization_regularization.json"
    )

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

    plot_results(
        dropout_results,
        architectures,
    )

    print(
        "\nAll normalization and "
        "regularization tests passed!"
    )

    plt.show()


if __name__ == "__main__":

    main()
