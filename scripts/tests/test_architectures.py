
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from scripts.project_paths import RESULTS_DIR

from scripts.training.architectures import (
    build_model,
    get_architecture,
    REGULARIZATION,
)

from scripts.training.model_config import (
    profile_architecture,
)


ARCHITECTURE_IDS = (
    "A0", "A1", "A2", "A3", "A4",
    "A5", "A6", "S009", "S015",
)

EXPECTED_PARAMETERS = {
    "A0": 20995,
    "A1": 5987,
    "A2": 1083,
    "A3": 3443,
    "A4": 2427,
    "A5": 1275,
    "A6": 1083,
    "S009": 479,
    "S015": 991,
}

OUTPUT_DIR = RESULTS_DIR / "architecture_design"

SEED = 42


def count_parameters(weights):

    return sum(
        int(np.prod(w.shape))
        for w in weights
    )


def verify_model(architecture_id, regularization_id):

    tf.keras.backend.clear_session()

    model = build_model(
        architecture_id,
        regularization_id,
        seed=SEED,
    )

    config = REGULARIZATION[regularization_id]

    architecture = get_architecture(
        architecture_id
    )

    profile = profile_architecture(
        architecture
    )

    original = EXPECTED_PARAMETERS[architecture_id]

    assert profile["parameters"] == original

    # Verify parameter overhead.

    channels = (
        32 + 16
        if architecture_id == "A0"
        else sum(
            spec.filters
            for spec in architecture.convolutions
        )
    )

    expected_trainable = original
    expected_non_trainable = 0

    if config.batch_normalization:

        expected_trainable += channels
        expected_non_trainable = 2 * channels

    trainable = count_parameters(
        model.trainable_weights
    )

    non_trainable = count_parameters(
        model.non_trainable_weights
    )

    assert trainable == expected_trainable

    assert non_trainable == expected_non_trainable

    assert model.count_params() == (
        expected_trainable
        + expected_non_trainable
    )

    assert model.input_shape == (
        None, 49, 13, 1
    )

    assert model.output_shape == (
        None, 3
    )

    # Verify inference and batch handling.

    rng = np.random.default_rng(SEED)

    inputs = rng.normal(
        size=(8, 49, 13, 1)
    ).astype(np.float32)

    outputs = model(
        inputs,
        training=False,
    ).numpy()

    assert outputs.shape == (8, 3)
    assert np.all(np.isfinite(outputs))

    single_outputs = np.concatenate([
        model(
            inputs[i:i + 1],
            training=False,
        ).numpy()
        for i in range(len(inputs))
    ])

    assert np.allclose(
        outputs,
        single_outputs,
        atol=1e-5,
        rtol=1e-5,
    )

    repeated = model(
        inputs,
        training=False,
    ).numpy()

    assert np.allclose(
        outputs,
        repeated,
        atol=1e-6,
    )

    # Verify regularization configuration.

    bn_layers = [
        layer for layer in model.layers
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization,
        )
    ]

    dropout_layers = [
        layer for layer in model.layers
        if isinstance(
            layer,
            tf.keras.layers.Dropout,
        )
    ]

    expected_bn = (
        2 if architecture_id == "A0"
        else len(architecture.convolutions)
    )

    assert len(bn_layers) == (
        expected_bn
        if config.batch_normalization
        else 0
    )

    assert len(dropout_layers) == (
        1 if config.dropout > 0 else 0
    )

    if dropout_layers:

        assert np.isclose(
            dropout_layers[0].rate,
            config.dropout,
        )

    if config.l2 > 0:

        assert len(model.losses) > 0

        assert all(
            np.isfinite(loss.numpy())
            for loss in model.losses
        )

    else:

        assert len(model.losses) == 0

    # Verify training gradients.

    labels = tf.constant(
        [0, 1, 2, 0, 1, 2, 0, 1]
    )

    loss_function = (
        tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    with tf.GradientTape() as tape:

        logits = model(
            inputs,
            training=True,
        )

        loss = loss_function(
            labels,
            logits,
        )

        if model.losses:
            loss += tf.add_n(model.losses)

    gradients = tape.gradient(
        loss,
        model.trainable_weights,
    )

    assert np.isfinite(loss.numpy())

    for gradient in gradients:

        assert gradient is not None

        assert np.all(
            np.isfinite(gradient.numpy())
        )

    # Verify Keras serialization.

    expected = model(
        inputs,
        training=False,
    ).numpy()

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "model.keras"

        model.save(path)

        restored = tf.keras.models.load_model(
            path,
            compile=False,
        )

        actual = restored(
            inputs,
            training=False,
        ).numpy()

        serialization_error = float(
            np.max(np.abs(expected - actual))
        )

        assert np.allclose(
            expected,
            actual,
            atol=1e-6,
            rtol=1e-6,
        )

    return {
        "architecture": architecture_id,
        "regularization": regularization_id,
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
        "total_parameters": model.count_params(),
        "expected_folded_parameters": original,
        "macs": profile["macs"],
        "serialization_error": serialization_error,
        "gradient_verification": True,
        "status": "passed",
    }


def main():

    print("Keras Architecture Verification")
    print("===============================")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for architecture_id in ARCHITECTURE_IDS:

        for regularization_id in REGULARIZATION:

            result = verify_model(
                architecture_id,
                regularization_id,
            )

            results.append(result)

            print(
                f"{architecture_id:5s} "
                f"{regularization_id:3s} | "
                f"Params: "
                f"{result['total_parameters']:6,d} | "
                f"MACs: "
                f"{result['macs']:9,d} | "
                f"Passed"
            )

    assert len(results) == 45

    report = {
        "architectures": len(ARCHITECTURE_IDS),
        "regularization_configurations":
            len(REGULARIZATION),
        "verified_models": len(results),
        "models_trained": False,
        "results": results,
    }

    path = (
        OUTPUT_DIR
        / "architecture_verification.json"
    )

    with path.open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\nVerified models:", len(results))
    print("Saved:", path)
    print("\nAll architecture checks passed!")


if __name__ == "__main__":
    main()
