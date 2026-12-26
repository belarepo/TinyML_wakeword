
import argparse
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

from scripts.project_paths import (
    MODELS_DIR,
    RESULTS_DIR,
)

from scripts.training.architectures import (
    build_model,
    get_architecture,
    REGULARIZATION,
)

from scripts.training.model_config import (
    profile_architecture,
)

from scripts.training.dataset_loader import (
    load_split,
    load_training_datasets,
    CLASS_NAMES,
)


ARCHITECTURE_IDS = (
    "A0", "A1", "A2", "A3", "A4",
    "A5", "A6", "S009", "S015",
)

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 15

MONITOR = "val_cross_entropy"


def compile_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),

        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.SparseCategoricalCrossentropy(
                from_logits=True,
                name="cross_entropy",
            ),
        ],
    )


def create_callbacks(model_path, result_dir):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor=MONITOR,
            mode="min",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=MONITOR,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor=MONITOR,
            mode="min",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.CSVLogger(
            str(result_dir / "training_log.csv")
        ),

        tf.keras.callbacks.TerminateOnNaN(),
    ]


def evaluate_model(model, split):

    X, y = load_split(split)

    logits = model.predict(
        X,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    assert np.all(np.isfinite(logits))

    probabilities = tf.nn.softmax(
        logits,
        axis=-1,
    ).numpy()

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2],
    )

    report = classification_report(
        y,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    tp = int(matrix[0, 0])
    fn = int(matrix[0, 1:].sum())
    fp = int(matrix[1:, 0].sum())
    tn = int(matrix[1:, 1:].sum())

    cross_entropy = (
        tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        )(y, logits).numpy()
    )

    return {
        "samples": len(y),
        "cross_entropy": float(cross_entropy),
        "accuracy": float(np.mean(y == predictions)),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "yes_precision": report["yes"]["precision"],
        "yes_recall": report["yes"]["recall"],
        "background_recall":
            report["background"]["recall"],
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def plot_history(history, best_epoch, result_dir):

    epochs = np.arange(
        1,
        len(history["loss"]) + 1,
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
        constrained_layout=True,
    )

    metrics = (
        ("cross_entropy", "Classification cross-entropy"),
        ("accuracy", "Classification accuracy"),
        ("loss", "Total training objective"),
    )

    for ax, (metric, title) in zip(
        axes.flat,
        metrics,
    ):

        ax.plot(
            epochs,
            history[metric],
            label="Training",
        )

        ax.plot(
            epochs,
            history[f"val_{metric}"],
            label="Validation",
        )

        ax.axvline(
            best_epoch,
            linestyle="--",
            label="Best epoch",
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.2)

    ax = axes[1, 1]

    if "learning_rate" in history:

        ax.plot(
            epochs,
            history["learning_rate"],
        )

        ax.set_yscale("log")

    ax.set_title("Learning rate")
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)

    fig.savefig(
        result_dir / "learning_curves.png",
        dpi=180,
    )

    plt.close(fig)


def plot_confusion_matrices(
    training,
    validation,
    result_dir,
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5),
        constrained_layout=True,
    )

    for ax, metrics, title in (
        (axes[0], training, "Training"),
        (axes[1], validation, "Validation"),
    ):

        matrix = np.asarray(
            metrics["confusion_matrix"]
        )

        normalized = (
            matrix
            / matrix.sum(axis=1, keepdims=True)
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=normalized,
            display_labels=CLASS_NAMES,
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format=".2%",
            colorbar=False,
        )

        ax.set_title(title)

    fig.savefig(
        result_dir / "confusion_matrices.png",
        dpi=180,
    )

    plt.close(fig)


def print_metrics(metrics, title):

    print(f"\n--- {title} ---")

    print(
        f"Cross-entropy: "
        f"{metrics['cross_entropy']:.6f}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        f"Yes precision: "
        f"{metrics['yes_precision']:.2%}"
    )

    print(
        f"Yes recall: "
        f"{metrics['yes_recall']:.2%}"
    )

    print(
        f"Background recall: "
        f"{metrics['background_recall']:.2%}"
    )

    print(
        f"False positive rate: "
        f"{metrics['false_positive_rate']:.2%}"
    )

    print(
        f"False negative rate: "
        f"{metrics['false_negative_rate']:.2%}"
    )

    print("Confusion matrix:")

    print(
        np.asarray(metrics["confusion_matrix"])
    )


def train(
    architecture_id,
    regularization_id,
    epochs=MAX_EPOCHS,
    seed=SEED,
    overwrite=False,
):

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(seed)

    run_name = (
        f"{architecture_id}_{regularization_id}"
        f"_seed{seed}"
    )

    model_dir = MODELS_DIR / "trained" / run_name

    result_dir = RESULTS_DIR / "training" / run_name

    model_path = model_dir / "best_model.keras"

    report_path = result_dir / "training_results.json"

    if not overwrite and (
        model_path.exists()
        or report_path.exists()
    ):

        raise FileExistsError(
            f"Run already exists: {run_name}. "
            "Use --overwrite to replace it."
        )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_dataset, val_dataset = (
        load_training_datasets(
            batch_size=BATCH_SIZE,
            seed=seed,
        )
    )

    model = build_model(
        architecture_id,
        regularization_id,
        seed=seed,
    )

    compile_model(model)

    print("\nTraining:", run_name)

    model.summary()

    start = time.perf_counter()

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=create_callbacks(
            model_path,
            result_dir,
        ),
        verbose=2,
    )

    elapsed = time.perf_counter() - start

    history = {
        key: [float(v) for v in values]
        for key, values in history.history.items()
    }

    assert all(
        np.all(np.isfinite(values))
        for values in history.values()
    ), "Non-finite training history"

    best_epoch = int(
        np.argmin(history[MONITOR])
    ) + 1

    # Load the actual best saved checkpoint.

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
    )

    training = evaluate_model(model, "train")

    validation = evaluate_model(
        model,
        "validation",
    )

    assert np.isclose(
        validation["cross_entropy"],
        history[MONITOR][best_epoch - 1],
        atol=1e-4,
        rtol=1e-4,
    )

    profile = profile_architecture(
        get_architecture(architecture_id)
    )

    report = {
        "run_name": run_name,
        "architecture": architecture_id,
        "regularization": regularization_id,
        "seed": seed,
        "optimizer": "Adam",
        "initial_learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": epochs,
        "completed_epochs": len(history["loss"]),
        "best_epoch": best_epoch,
        "training_seconds": elapsed,
        "training_parameters": model.count_params(),
        "expected_inference_parameters":
            profile["parameters"],
        "macs": profile["macs"],
        "int8_parameter_bytes":
            profile["int8_parameter_bytes"],
        "peak_int8_activation_bytes":
            profile["peak_int8_activation_bytes"],
        "keras_file_bytes": model_path.stat().st_size,
        "training": training,
        "validation": validation,
        "history": history,
        "test_dataset_used": False,
        "hardware_measured": False,
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    plot_history(
        history,
        best_epoch,
        result_dir,
    )

    plot_confusion_matrices(
        training,
        validation,
        result_dir,
    )

    print("\nTraining completed!")
    print("Best epoch:", best_epoch)
    print(f"Training time: {elapsed:.2f} seconds")

    print_metrics(training, "Training results")

    print_metrics(validation, "Validation results")

    print("\nSaved model:", model_path)
    print("Saved results:", report_path)

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURE_IDS,
        default="A2",
    )

    parser.add_argument(
        "--regularization",
        choices=tuple(REGULARIZATION),
        default="R0",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")

    train(
        args.architecture,
        args.regularization,
        epochs=args.epochs,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
