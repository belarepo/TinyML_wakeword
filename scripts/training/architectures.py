
from dataclasses import dataclass

import tensorflow as tf

from scripts.training.model_config import ARCHITECTURES

from scripts.experiments.convolutional_networks.architecture_scaling import (
    generate_architecture,
)


INPUT_SHAPE = (49, 13, 1)
NUM_CLASSES = 3

BN_MOMENTUM = 0.99
BN_EPSILON = 1e-3


@dataclass(frozen=True)
class RegularizationConfig:

    batch_normalization: bool = False
    dropout: float = 0.0
    l2: float = 0.0


REGULARIZATION = {
    "R0": RegularizationConfig(False, 0.0, 0.0),
    "R1": RegularizationConfig(True, 0.0, 0.0),
    "R2": RegularizationConfig(True, 0.2, 0.0),
    "R3": RegularizationConfig(True, 0.0, 1e-4),
    "R4": RegularizationConfig(True, 0.2, 1e-4),
}


def get_architecture(architecture_id):

    if architecture_id == "S009":

        return generate_architecture(
            width=0.5,
            depth=3,
            kernel=(5, 3),
            downsampling="early",
        )

    if architecture_id == "S015":

        return generate_architecture(
            width=0.5,
            depth=4,
            kernel=(5, 3),
            downsampling="early",
        )

    if architecture_id not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture: {architecture_id}"
        )

    return ARCHITECTURES[architecture_id]


def get_regularizer(config):

    if config.l2 == 0:
        return None

    return tf.keras.regularizers.L2(config.l2)


def normalization_activation(x, config, name):

    if config.batch_normalization:

        x = tf.keras.layers.BatchNormalization(
            momentum=BN_MOMENTUM,
            epsilon=BN_EPSILON,
            name=f"{name}_bn",
        )(x)

    return tf.keras.layers.ReLU(
        name=f"{name}_relu"
    )(x)


def convolution_block(x, spec, config, name):

    regularizer = get_regularizer(config)

    common = {
        "filters": spec.filters,
        "kernel_size": spec.kernel_size,
        "strides": spec.strides,
        "padding": spec.padding,
        "use_bias": not config.batch_normalization,
        "activation": None,
        "name": name,
    }

    if spec.operation == "standard":

        x = tf.keras.layers.Conv2D(
            **common,
            kernel_initializer="he_normal",
            kernel_regularizer=regularizer,
        )(x)

    else:

        x = tf.keras.layers.SeparableConv2D(
            **common,
            depth_multiplier=1,
            depthwise_initializer="he_normal",
            pointwise_initializer="he_normal",
            depthwise_regularizer=regularizer,
            pointwise_regularizer=regularizer,
        )(x)

    return normalization_activation(
        x,
        config,
        name,
    )


def build_model(
    architecture_id="A2",
    regularization_id="R4",
    seed=42,
):

    architecture = get_architecture(
        architecture_id
    )

    if regularization_id not in REGULARIZATION:
        raise ValueError(
            f"Unknown regularization: {regularization_id}"
        )

    config = REGULARIZATION[regularization_id]

    tf.keras.utils.set_random_seed(seed)

    regularizer = get_regularizer(config)

    inputs = tf.keras.Input(
        shape=INPUT_SHAPE,
        dtype=tf.float32,
        name="mfcc_input",
    )

    x = inputs

    if architecture_id == "A0":

        x = tf.keras.layers.Flatten(
            name="flatten"
        )(x)

        for i, units in enumerate((32, 16), start=1):

            name = f"dense{i}"

            x = tf.keras.layers.Dense(
                units,
                use_bias=not config.batch_normalization,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizer,
                name=name,
            )(x)

            x = normalization_activation(
                x,
                config,
                name,
            )

    else:

        for i, spec in enumerate(
            architecture.convolutions,
            start=1,
        ):

            x = convolution_block(
                x,
                spec,
                config,
                name=f"conv{i}",
            )

        x = tf.keras.layers.GlobalAveragePooling2D(
            name="gap"
        )(x)

    if config.dropout > 0:

        x = tf.keras.layers.Dropout(
            rate=config.dropout,
            seed=seed,
            name="dropout",
        )(x)

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        kernel_initializer="glorot_uniform",
        kernel_regularizer=regularizer,
        name="classifier",
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{architecture_id}_{regularization_id}",
    )


if __name__ == "__main__":

    model = build_model("A2", "R4")

    model.summary()
