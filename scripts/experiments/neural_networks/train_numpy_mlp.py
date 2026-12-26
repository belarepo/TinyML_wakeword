import json
import time

import numpy as np
import matplotlib.pyplot as plt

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

from scripts.experiments.neural_networks.forward_propagation import (
    create_mfcc_network,
)

from scripts.experiments.neural_networks.backpropagation import (
    loss_and_gradients,
)

from scripts.experiments.neural_networks.gradient_descent import (
    SGD,
)

from scripts.experiments.neural_networks.loss_functions import (
    sparse_cross_entropy,
    classification_accuracy,
)


# ==========================================
# Configuration
# ==========================================

SEED = 42

BATCH_SIZE = 32
LEARNING_RATE = 0.01
MAX_EPOCHS = 50
PATIENCE = 10

NUM_CLASSES = 3

CLASS_NAMES = [
    "yes",
    "unknown",
    "background",
]

MODEL_DIR = MODELS_DIR / "numpy_mlp"
RESULT_DIR = RESULTS_DIR / "numpy_mlp"

MODEL_PATH = MODEL_DIR / "best_model.npz"


# ==========================================
# Dataset loading
# ==========================================

def load_dataset(split):

    path = NORMALIZED_DIR / f"{split}.npz"

    with np.load(path, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]

    if X.shape[1:] != (49, 13, 1):
        raise ValueError("Invalid feature shape")

    if X.dtype != np.float32:
        raise ValueError("Expected Float32 features")

    if X.shape[0] != y.shape[0]:
        raise ValueError("Dataset size mismatch")

    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite features")

    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected integer labels")

    if np.any(y < 0) or np.any(y >= NUM_CLASSES):
        raise ValueError("Invalid class labels")

    X = X.reshape(len(y), -1)

    print(f"\n{split.upper()} dataset")

    print("Input shape:", X.shape)
    print("Label shape:", y.shape)

    print(
        "Class distribution:",
        np.bincount(y, minlength=NUM_CLASSES)
    )

    return X, y


# ==========================================
# Dataset evaluation
# ==========================================

def evaluate(network, X, y):

    logits = network.forward(X)

    loss = float(
        sparse_cross_entropy(logits, y)
    )

    accuracy = float(
        classification_accuracy(logits, y)
    )

    predictions = np.argmax(
        logits,
        axis=-1
    )

    macro_f1 = float(
        f1_score(
            y,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
    )

    if not np.isfinite(loss):
        raise FloatingPointError(
            "Non-finite evaluation loss"
        )

    return {
        "loss": loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "predictions": predictions,
    }


# ==========================================
# Model checkpointing
# ==========================================

def save_model(network, path):

    parameters = {}

    for i, layer in enumerate(network.layers):

        parameters[f"W{i}"] = layer.weights
        parameters[f"b{i}"] = layer.biases

    np.savez(
        path,
        **parameters
    )


def load_model(network, path):

    with np.load(path, allow_pickle=False) as data:

        for i, layer in enumerate(network.layers):

            weights = data[f"W{i}"]
            biases = data[f"b{i}"]

            if weights.shape != layer.weights.shape:
                raise ValueError("Weight shape mismatch")

            if biases.shape != layer.biases.shape:
                raise ValueError("Bias shape mismatch")

            layer.weights[...] = weights
            layer.biases[...] = biases


# ==========================================
# Train one epoch
# ==========================================

def train_epoch(
    network,
    optimizer,
    X,
    y,
    rng
):

    indices = rng.permutation(len(y))

    total_loss = 0.0
    total_samples = 0

    gradient_norms = []

    for start in range(0, len(y), BATCH_SIZE):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        batch_X = X[batch_indices]
        batch_y = y[batch_indices]

        loss, gradients = loss_and_gradients(
            network,
            batch_X,
            batch_y
        )

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss"
            )

        gradient_norm = np.sqrt(
            sum(
                np.sum(g["weights"] ** 2)
                + np.sum(g["biases"] ** 2)
                for g in gradients
            )
        )

        gradient_norms.append(
            float(gradient_norm)
        )

        optimizer.step(
            network,
            gradients
        )

        # Weighted average accounts for
        # the smaller final batch.

        total_loss += float(loss) * len(batch_y)

        total_samples += len(batch_y)

    assert total_samples == len(y)

    return {
        "online_loss": total_loss / total_samples,
        "mean_gradient_norm": float(
            np.mean(gradient_norms)
        ),
        "max_gradient_norm": float(
            np.max(gradient_norms)
        ),
    }


# ==========================================
# Complete training loop
# ==========================================

def train(
    network,
    X_train,
    y_train,
    X_val,
    y_val
):

    rng = np.random.default_rng(SEED)

    optimizer = SGD(
        learning_rate=LEARNING_RATE
    )

    history = []

    # Evaluate before any parameter updates.

    initial_train = evaluate(
        network,
        X_train,
        y_train
    )

    initial_val = evaluate(
        network,
        X_val,
        y_val
    )

    history.append({
        "epoch": 0,
        "train_loss": initial_train["loss"],
        "train_accuracy": initial_train["accuracy"],
        "train_macro_f1": initial_train["macro_f1"],
        "val_loss": initial_val["loss"],
        "val_accuracy": initial_val["accuracy"],
        "val_macro_f1": initial_val["macro_f1"],
        "seconds": 0.0,
    })

    best_val_loss = initial_val["loss"]
    best_epoch = 0
    epochs_without_improvement = 0

    save_model(network, MODEL_PATH)

    print("\n--- Training ---")

    print(
        f"{'Epoch':>5}"
        f"{'Train Loss':>13}"
        f"{'Train Acc':>12}"
        f"{'Val Loss':>12}"
        f"{'Val Acc':>11}"
        f"{'Val F1':>10}"
        f"{'Time(s)':>10}"
    )

    def print_epoch(row):

        print(
            f"{row['epoch']:5d}"
            f"{row['train_loss']:13.6f}"
            f"{row['train_accuracy'] * 100:11.2f}%"
            f"{row['val_loss']:12.6f}"
            f"{row['val_accuracy'] * 100:10.2f}%"
            f"{row['val_macro_f1']:10.4f}"
            f"{row['seconds']:10.3f}"
        )

    print_epoch(history[0])

    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.perf_counter()

        epoch_stats = train_epoch(
            network,
            optimizer,
            X_train,
            y_train,
            rng
        )

        # Evaluate both datasets using the
        # same end-of-epoch model parameters.

        train_metrics = evaluate(
            network,
            X_train,
            y_train
        )

        val_metrics = evaluate(
            network,
            X_val,
            y_val
        )

        elapsed = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,

            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],

            "online_loss": epoch_stats["online_loss"],

            "mean_gradient_norm":
                epoch_stats["mean_gradient_norm"],

            "max_gradient_norm":
                epoch_stats["max_gradient_norm"],

            "seconds": elapsed,
        }

        history.append(row)

        print_epoch(row)

        # Save the best validation checkpoint.

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]

            best_epoch = epoch

            epochs_without_improvement = 0

            save_model(
                network,
                MODEL_PATH
            )

        else:

            epochs_without_improvement += 1

        # Early stopping.

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    training_seconds = (
        time.perf_counter() - training_start
    )

    completed_epochs = len(history) - 1

    expected_updates = (
        completed_epochs
        * int(np.ceil(len(y_train) / BATCH_SIZE))
    )

    assert optimizer.iterations == expected_updates

    # Restore the best model, not the last model.

    load_model(
        network,
        MODEL_PATH
    )

    restored_val = evaluate(
        network,
        X_val,
        y_val
    )

    np.testing.assert_allclose(
        restored_val["loss"],
        best_val_loss,
        atol=1e-6,
        rtol=1e-6
    )

    print("\n--- Training Summary ---")

    print("Completed epochs:", completed_epochs)
    print("Parameter updates:", optimizer.iterations)
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)

    print(
        "Total training time:",
        f"{training_seconds:.3f} seconds"
    )

    print(
        "Mean epoch time:",
        f"{training_seconds / completed_epochs:.3f} seconds"
    )

    print("Best checkpoint restored: True")

    summary = {
        "completed_epochs": completed_epochs,
        "parameter_updates": optimizer.iterations,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "training_seconds": training_seconds,
    }

    return history, summary


# ==========================================
# Classification evaluation
# ==========================================

def classification_evaluation(
    network,
    X,
    y,
    split
):

    metrics = evaluate(
        network,
        X,
        y
    )

    predictions = metrics["predictions"]

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2]
    )

    report = classification_report(
        y,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    # Wake-word-specific binary metrics.

    true_positive = int(matrix[0, 0])

    false_negative = int(
        matrix[0, 1:].sum()
    )

    false_positive = int(
        matrix[1:, 0].sum()
    )

    true_negative = int(
        matrix[1:, 1:].sum()
    )

    fpr = false_positive / (
        false_positive + true_negative
    )

    fnr = false_negative / (
        false_negative + true_positive
    )

    print(f"\n--- {split.upper()} Evaluation ---")

    print("Loss:", metrics["loss"])

    print(
        "Accuracy:",
        f"{metrics['accuracy'] * 100:.4f}%"
    )

    print("Macro F1:", metrics["macro_f1"])

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    print("\nWake-word detection metrics")

    print("True positives:", true_positive)
    print("False positives:", false_positive)
    print("True negatives:", true_negative)
    print("False negatives:", false_negative)

    print(
        "Sample-level false positive rate:",
        f"{100 * fpr:.4f}%"
    )

    print(
        "Sample-level false negative rate:",
        f"{100 * fnr:.4f}%"
    )

    return {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


# ==========================================
# Learning curve visualization
# ==========================================

def plot_learning_curves(history, best_epoch):

    epochs = [
        row["epoch"]
        for row in history
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    metrics = [
        ("loss", "Cross-Entropy Loss"),
        ("accuracy", "Classification Accuracy"),
        ("macro_f1", "Macro F1-score"),
    ]

    for ax, (metric, title) in zip(
        axes.flat,
        metrics
    ):

        ax.plot(
            epochs,
            [r[f"train_{metric}"] for r in history],
            label="Training",
            linewidth=2
        )

        ax.plot(
            epochs,
            [r[f"val_{metric}"] for r in history],
            label="Validation",
            linewidth=2
        )

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="green",
            label="Best checkpoint"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.25)

    # Gradient magnitude.

    axes[1, 1].plot(
        epochs[1:],
        [
            r["mean_gradient_norm"]
            for r in history[1:]
        ],
        label="Mean gradient norm"
    )

    axes[1, 1].plot(
        epochs[1:],
        [
            r["max_gradient_norm"]
            for r in history[1:]
        ],
        label="Maximum gradient norm"
    )

    axes[1, 1].set_title("Gradient Magnitude")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("L2 norm")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(
        "NumPy MLP Training Analysis",
        fontsize=16
    )

    fig.tight_layout()

    path = RESULT_DIR / "learning_curves.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


# ==========================================
# Confusion matrix visualization
# ==========================================

def plot_confusion_matrices(
    baseline,
    trained
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5)
    )

    for ax, result, title in zip(
        axes,
        [baseline, trained],
        ["Untrained MLP", "Trained MLP"]
    ):

        matrix = np.asarray(
            result["confusion_matrix"]
        )

        normalized = matrix / matrix.sum(
            axis=1,
            keepdims=True
        )

        image = ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(NUM_CLASSES):

            for j in range(NUM_CLASSES):

                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]}\n"
                    f"{normalized[i, j] * 100:.1f}%",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if normalized[i, j] > 0.5
                        else "black"
                    )
                )

        ax.set_xticks(
            range(NUM_CLASSES),
            CLASS_NAMES
        )

        ax.set_yticks(
            range(NUM_CLASSES),
            CLASS_NAMES
        )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(title)

    fig.colorbar(
        image,
        ax=axes,
        fraction=0.025
    )

    path = RESULT_DIR / "confusion_matrices.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)


# ==========================================
# Save experimental results
# ==========================================

def save_results(
    network,
    history,
    summary,
    baseline_train,
    baseline_val,
    final_train,
    final_val
):

    results = {
        "configuration": {
            "architecture": [637, 32, 16, 3],
            "optimizer": "SGD",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,
            "parameters": int(
                network.num_parameters
            ),
            "parameter_memory": int(
                network.parameter_memory
            ),
            "class_names": CLASS_NAMES,
            "test_dataset_used": False,
        },

        "training_summary": summary,

        "baseline_train": baseline_train,
        "baseline_validation": baseline_val,

        "trained_train": final_train,
        "trained_validation": final_val,

        "history": history,
    }

    path = RESULT_DIR / "training_results.json"

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("Saved:", path)


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Complete NumPy MLP Training")
    print("===========================")

    X_train, y_train = load_dataset("train")

    X_val, y_val = load_dataset("validation")

    assert len(y_train) == 9684
    assert len(y_val) == 855

    network = create_mfcc_network()

    print("\n--- Network Configuration ---")

    print("Architecture: 637 -> 32 -> 16 -> 3")
    print("Parameters:", network.num_parameters)
    print("Learning rate:", LEARNING_RATE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Early stopping patience:", PATIENCE)

    # Untrained baseline.

    baseline_train = classification_evaluation(
        network,
        X_train,
        y_train,
        "Untrained Training"
    )

    baseline_val = classification_evaluation(
        network,
        X_val,
        y_val,
        "Untrained Validation"
    )

    # Train using our own NumPy implementation.

    history, summary = train(
        network,
        X_train,
        y_train,
        X_val,
        y_val
    )

    # Evaluate restored best checkpoint.

    final_train = classification_evaluation(
        network,
        X_train,
        y_train,
        "Trained Training"
    )

    final_val = classification_evaluation(
        network,
        X_val,
        y_val,
        "Trained Validation"
    )

    print("\n--- Baseline Comparison ---")

    print(
        f"Training accuracy: "
        f"{baseline_train['accuracy'] * 100:.2f}%"
        f" -> "
        f"{final_train['accuracy'] * 100:.2f}%"
    )

    print(
        f"Validation accuracy: "
        f"{baseline_val['accuracy'] * 100:.2f}%"
        f" -> "
        f"{final_val['accuracy'] * 100:.2f}%"
    )

    print(
        f"Validation macro F1: "
        f"{baseline_val['macro_f1']:.4f}"
        f" -> "
        f"{final_val['macro_f1']:.4f}"
    )

    print(
        f"Validation loss: "
        f"{baseline_val['loss']:.6f}"
        f" -> "
        f"{final_val['loss']:.6f}"
    )

    print("\n--- Model Storage ---")

    print("Model path:", MODEL_PATH)

    print(
        "Raw parameter memory:",
        network.parameter_memory,
        "bytes"
    )

    print(
        "Checkpoint file size:",
        MODEL_PATH.stat().st_size,
        "bytes"
    )

    save_results(
        network,
        history,
        summary,
        baseline_train,
        baseline_val,
        final_train,
        final_val
    )

    plot_learning_curves(
        history,
        summary["best_epoch"]
    )

    plot_confusion_matrices(
        baseline_val,
        final_val
    )

    print("\nTraining pipeline completed successfully!")
    print("Test dataset remains untouched.")

    plt.show()


if __name__ == "__main__":
    main()