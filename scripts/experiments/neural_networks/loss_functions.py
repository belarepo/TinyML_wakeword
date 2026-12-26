import numpy as np
import matplotlib.pyplot as plt

from scripts.project_paths import NORMALIZED_DIR

from scripts.experiments.neural_networks.forward_propagation import (
    create_mfcc_network,
)


# ==========================================
# Softmax
# ==========================================

def softmax(logits):

    logits = np.asarray(
        logits,
        dtype=np.float32
    )

    shifted = logits - np.max(
        logits,
        axis=-1,
        keepdims=True
    )

    exponentials = np.exp(shifted)

    probabilities = exponentials / np.sum(
        exponentials,
        axis=-1,
        keepdims=True
    )

    return probabilities


# ==========================================
# Log-Softmax
# ==========================================

def log_softmax(logits):

    logits = np.asarray(
        logits,
        dtype=np.float32
    )

    shifted = logits - np.max(
        logits,
        axis=-1,
        keepdims=True
    )

    log_sum_exp = np.log(
        np.sum(
            np.exp(shifted),
            axis=-1,
            keepdims=True
        )
    )

    return shifted - log_sum_exp


# ==========================================
# Sparse categorical cross-entropy
# ==========================================

def sparse_cross_entropy(
    logits,
    labels,
    reduction="mean"
):

    logits = np.asarray(
        logits,
        dtype=np.float32
    )

    labels = np.asarray(labels)

    if not np.issubdtype(
        labels.dtype,
        np.integer
    ):
        raise ValueError("Labels must be integers")

    if logits.ndim == 1:
        logits = logits[np.newaxis, :]

    if logits.ndim != 2:
        raise ValueError("Invalid logits dimensions")

    labels = labels.reshape(-1)

    if logits.shape[0] != labels.size:
        raise ValueError("Batch size mismatch")

    if np.any(labels < 0):
        raise ValueError("Negative class label")

    if np.any(labels >= logits.shape[1]):
        raise ValueError("Class label out of range")

    log_probs = log_softmax(logits)

    sample_indices = np.arange(labels.size)

    losses = -log_probs[
        sample_indices,
        labels
    ]

    if reduction == "none":
        return losses

    if reduction == "mean":
        return np.mean(losses)

    if reduction == "sum":
        return np.sum(losses)

    raise ValueError("Invalid reduction mode")


# ==========================================
# Classification accuracy
# ==========================================

def classification_accuracy(logits, labels):

    predictions = np.argmax(
        logits,
        axis=-1
    )

    return np.mean(
        predictions == labels
    )


# ==========================================
# Numerical verification
# ==========================================

def verify_functions():

    logits = np.array(
        [1.035, -0.370, 0.294],
        dtype=np.float32
    )

    probabilities = softmax(logits)

    np.testing.assert_allclose(
        np.sum(probabilities),
        1.0,
        atol=1e-6
    )

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    assert (
        np.argmax(probabilities)
        == np.argmax(logits)
    )

    # Softmax invariance to constant shifts

    shifted_probs = softmax(
        logits + 100.0
    )

    np.testing.assert_allclose(
        probabilities,
        shifted_probs,
        atol=1e-5
    )

    # Uniform prediction

    uniform_logits = np.zeros(
        3,
        dtype=np.float32
    )

    uniform_loss = sparse_cross_entropy(
        uniform_logits,
        np.array([0])
    )

    np.testing.assert_allclose(
        uniform_loss,
        np.log(3),
        atol=1e-6
    )

    # Numerical stability

    extreme_logits = np.array(
        [
            [1000, 1001, 1002],
            [-1000, -1001, -1002],
            [1000, -1000, 0]
        ],
        dtype=np.float32
    )

    extreme_probs = softmax(
        extreme_logits
    )

    extreme_losses = sparse_cross_entropy(
        extreme_logits,
        np.array([2, 0, 1]),
        reduction="none"
    )

    assert np.all(
        np.isfinite(extreme_probs)
    )

    assert np.all(
        np.isfinite(extreme_losses)
    )

    np.testing.assert_allclose(
        np.sum(extreme_probs, axis=-1),
        np.ones(3),
        atol=1e-6
    )

    print("All numerical verification tests passed!")

    print("\n--- Numerical Stability Test ---")

    print("Extreme logits:")
    print(extreme_logits)

    print("\nStable Softmax probabilities:")
    print(extreme_probs)

    print("\nStable cross-entropy losses:")
    print(extreme_losses)


# ==========================================
# Single-sample experiment
# ==========================================

def single_sample_experiment():

    logits = np.array(
        [1.035, -0.370, 0.294],
        dtype=np.float32
    )

    probabilities = softmax(logits)

    print("\n--- Single-Sample Experiment ---")

    print("Logits:", logits)
    print("Probabilities:", probabilities)

    print(
        "Probability sum:",
        np.sum(probabilities)
    )

    class_names = [
        "yes",
        "unknown",
        "background"
    ]

    for class_id, class_name in enumerate(
        class_names
    ):

        loss = sparse_cross_entropy(
            logits,
            np.array([class_id])
        )

        direct_loss = -np.log(
            probabilities[class_id]
        )

        np.testing.assert_allclose(
            loss,
            direct_loss,
            atol=1e-6
        )

        print(
            f"Actual class: {class_name:<12}"
            f" Loss: {loss:.6f}"
        )


# ==========================================
# Real MFCC samples
# ==========================================

def real_sample_experiment(network, X, y):

    class_names = [
        "yes",
        "unknown",
        "background"
    ]

    indices = [
        np.flatnonzero(y == class_id)[0]
        for class_id in range(3)
    ]

    samples = X[indices].reshape(3, -1)

    labels = y[indices]

    logits = network.forward(samples)

    probabilities = softmax(logits)

    losses = sparse_cross_entropy(
        logits,
        labels,
        reduction="none"
    )

    predictions = np.argmax(
        probabilities,
        axis=-1
    )

    print("\n--- Real MFCC Sample Experiment ---")

    for i in range(len(labels)):

        print("\nSample:", i + 1)

        print(
            "Actual class:",
            class_names[labels[i]]
        )

        print("Logits:", logits[i])

        print(
            "Probabilities:",
            probabilities[i]
        )

        print(
            "Correct class probability:",
            probabilities[i, labels[i]]
        )

        print(
            "Predicted class:",
            class_names[predictions[i]]
        )

        print("Cross-entropy loss:", losses[i])

    print("\nMean sample loss:", np.mean(losses))

    print(
        "Sample accuracy:",
        classification_accuracy(
            logits,
            labels
        )
    )

    return probabilities, labels


# ==========================================
# Full training dataset evaluation
# ==========================================

def evaluate_untrained_network(
    network,
    X,
    y
):

    inputs = X.reshape(
        X.shape[0],
        -1
    )

    logits = network.forward(inputs)

    probabilities = softmax(logits)

    losses = sparse_cross_entropy(
        logits,
        y,
        reduction="none"
    )

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = classification_accuracy(
        logits,
        y
    )

    confusion = np.zeros(
        (3, 3),
        dtype=np.int64
    )

    np.add.at(
        confusion,
        (y, predictions),
        1
    )

    print("\n--- Untrained Network Evaluation ---")

    print("Number of samples:", len(y))

    print("Mean loss:", np.mean(losses))
    print("Minimum loss:", np.min(losses))
    print("Maximum loss:", np.max(losses))

    print(
        "Accuracy:",
        f"{accuracy * 100:.4f}%"
    )

    print(
        "Uniform prediction reference loss:",
        np.log(3)
    )

    print(
        "Uniform random classification accuracy:",
        "33.3333%"
    )

    print("\nMean predicted probabilities:")
    print(np.mean(probabilities, axis=0))

    print("\nPrediction distribution:")
    print(
        np.bincount(
            predictions,
            minlength=3
        )
    )

    print("\nConfusion matrix:")
    print("Rows: actual, columns: predicted")
    print(confusion)

    assert np.all(np.isfinite(losses))

    assert confusion.sum() == len(y)

    np.testing.assert_allclose(
        np.sum(probabilities, axis=-1),
        np.ones(len(y)),
        atol=1e-6
    )

    return losses, confusion


# ==========================================
# TensorFlow reference verification
# ==========================================

def verify_tensorflow_reference():

    import tensorflow as tf

    rng = np.random.default_rng(42)

    logits = rng.normal(
        0.0,
        3.0,
        size=(128, 3)
    ).astype(np.float32)

    labels = rng.integers(
        0,
        3,
        size=128,
        dtype=np.int32
    )

    numpy_probs = softmax(logits)

    tensorflow_probs = tf.nn.softmax(
        logits,
        axis=-1
    ).numpy()

    numpy_losses = sparse_cross_entropy(
        logits,
        labels,
        reduction="none"
    )

    tensorflow_losses = (
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels,
            logits=logits
        ).numpy()
    )

    probability_difference = np.max(
        np.abs(
            numpy_probs - tensorflow_probs
        )
    )

    loss_difference = np.max(
        np.abs(
            numpy_losses - tensorflow_losses
        )
    )

    np.testing.assert_allclose(
        numpy_probs,
        tensorflow_probs,
        atol=1e-6,
        rtol=1e-5
    )

    np.testing.assert_allclose(
        numpy_losses,
        tensorflow_losses,
        atol=1e-6,
        rtol=1e-5
    )

    print("\n--- TensorFlow Reference Verification ---")

    print(
        "Maximum Softmax difference:",
        probability_difference
    )

    print(
        "Maximum loss difference:",
        loss_difference
    )

    print("TensorFlow reference verified: True")


# ==========================================
# Visualization
# ==========================================

def plot_results(
    probabilities,
    labels,
    losses,
    confusion
):

    class_names = [
        "Yes",
        "Unknown",
        "Background"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    # Cross-entropy curve

    p = np.linspace(
        0.001,
        1.0,
        1000
    )

    axes[0, 0].plot(
        p,
        -np.log(p),
        linewidth=2
    )

    axes[0, 0].axhline(
        np.log(3),
        linestyle="--",
        label="Uniform prediction"
    )

    axes[0, 0].set_title(
        "Cross-Entropy Loss"
    )

    axes[0, 0].set_xlabel(
        "Correct Class Probability"
    )

    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    # Real sample probabilities

    positions = np.arange(3)
    width = 0.25

    for i in range(3):

        axes[0, 1].bar(
            positions + (i - 1) * width,
            probabilities[i],
            width,
            label=f"Actual: {class_names[labels[i]]}"
        )

    axes[0, 1].set_xticks(
        positions,
        class_names
    )

    axes[0, 1].set_ylim(0, 1)

    axes[0, 1].set_title(
        "Real Sample Predictions"
    )

    axes[0, 1].set_ylabel("Probability")
    axes[0, 1].legend()

    # Dataset loss distribution

    axes[1, 0].hist(
        losses,
        bins=60,
        edgecolor="black",
        alpha=0.75
    )

    axes[1, 0].axvline(
        np.mean(losses),
        linestyle="--",
        label="Mean loss"
    )

    axes[1, 0].axvline(
        np.log(3),
        linestyle=":",
        label="Uniform reference"
    )

    axes[1, 0].set_title(
        "Training Dataset Loss Distribution"
    )

    axes[1, 0].set_xlabel("Loss")
    axes[1, 0].set_ylabel("Sample Count")
    axes[1, 0].legend()

    # Confusion matrix

    image = axes[1, 1].imshow(
        confusion,
        cmap="Blues"
    )

    for i in range(3):
        for j in range(3):

            axes[1, 1].text(
                j,
                i,
                str(confusion[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if confusion[i, j] > confusion.max() / 2
                    else "black"
                )
            )

    axes[1, 1].set_xticks(
        positions,
        class_names
    )

    axes[1, 1].set_yticks(
        positions,
        class_names
    )

    axes[1, 1].set_xlabel(
        "Predicted Class"
    )

    axes[1, 1].set_ylabel(
        "Actual Class"
    )

    axes[1, 1].set_title(
        "Untrained Network Confusion Matrix"
    )

    fig.colorbar(
        image,
        ax=axes[1, 1]
    )

    fig.suptitle(
        "Softmax and Cross-Entropy Experiment",
        fontsize=16
    )

    fig.tight_layout()

    plt.show()


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Softmax and Cross-Entropy Experiment")
    print("====================================")

    verify_functions()

    single_sample_experiment()

    dataset_path = NORMALIZED_DIR / "train.npz"

    with np.load(
        dataset_path,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    network = create_mfcc_network()

    probabilities, labels = (
        real_sample_experiment(
            network,
            X,
            y
        )
    )

    losses, confusion = (
        evaluate_untrained_network(
            network,
            X,
            y
        )
    )

    verify_tensorflow_reference()

    print("\nAll loss function tests passed!")

    plot_results(
        probabilities,
        labels,
        losses,
        confusion
    )


if __name__ == "__main__":
    main()