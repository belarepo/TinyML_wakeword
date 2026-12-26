
import json
import csv

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import ConfusionMatrixDisplay

from scripts.project_paths import MODELS_DIR, RESULTS_DIR

from scripts.training.train_model import evaluate_model
from scripts.training.architectures import get_architecture
from scripts.training.model_config import profile_architecture


TRAINING_DIR = RESULTS_DIR / "training"
OUTPUT_DIR = RESULTS_DIR / "evaluation"

SELECTED = "S009_R4_seed42"

ARCHITECTURES = (
    "A0", "A1", "A2", "A3", "A4",
    "A5", "A6", "S009", "S015",
)

METRICS = (
    "accuracy",
    "macro_f1",
    "yes_precision",
    "yes_recall",
    "background_recall",
    "false_positive_rate",
    "false_negative_rate",
)


def load_reports():

    reports = {}

    for path in TRAINING_DIR.glob(
        "*/training_results.json"
    ):
        with path.open(encoding="utf-8") as file:
            report = json.load(file)

        reports[report["run_name"]] = report

    required = [
        f"{arch}_R4_seed42"
        for arch in ARCHITECTURES
    ] + [
        f"A2_R{i}_seed42"
        for i in range(4)
    ] + [
        "S009_R4_seed43",
        "S009_R4_seed44",
    ]

    missing = [
        name for name in required
        if name not in reports
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing experiments: {missing}"
        )

    print("Training reports loaded:", len(reports))

    return reports


def compare_architectures(reports):

    rows = []

    for arch in ARCHITECTURES:

        report = reports[f"{arch}_R4_seed42"]

        row = {
            "architecture": arch,
            "parameters":
                report["expected_inference_parameters"],
            "macs": report["macs"],
            "int8_parameter_bytes":
                report["int8_parameter_bytes"],
            "peak_int8_activation_bytes":
                report["peak_int8_activation_bytes"],
            "best_epoch": report["best_epoch"],
            "training_seconds":
                report["training_seconds"],
        }

        for metric in METRICS:
            row[metric] = report["validation"][metric]

        rows.append(row)

    rows.sort(
        key=lambda r: r["accuracy"],
        reverse=True,
    )

    print("\n--- ARCHITECTURE COMPARISON ---")

    print(
        f"{'Model':<7}"
        f"{'Params':>9}"
        f"{'MACs':>12}"
        f"{'Acc':>10}"
        f"{'F1':>9}"
        f"{'FPR':>10}"
    )

    for r in rows:
        print(
            f"{r['architecture']:<7}"
            f"{r['parameters']:>9,}"
            f"{r['macs']:>12,}"
            f"{r['accuracy']:>10.2%}"
            f"{r['macro_f1']:>9.4f}"
            f"{r['false_positive_rate']:>10.2%}"
        )

    with (OUTPUT_DIR / "architecture_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    return rows


def reproducibility(reports):

    runs = [
        reports[f"S009_R4_seed{seed}"]
        for seed in (42, 43, 44)
    ]

    results = {}

    print("\n--- REPRODUCIBILITY ---")
    print("Seeds: 42, 43, 44")

    for metric in METRICS:

        values = np.array([
            run["validation"][metric]
            for run in runs
        ])

        results[metric] = {
            "values": values.tolist(),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
        }

        print(
            f"{metric:<24}"
            f"{values.mean():.4f} "
            f"+/- {values.std(ddof=1):.4f}"
        )

    return results


def convergence_analysis(report):

    history = report["history"]
    best = report["best_epoch"]

    train = report["training"]
    val = report["validation"]

    results = {
        "completed_epochs":
            report["completed_epochs"],
        "best_epoch": best,
        "training_seconds":
            report["training_seconds"],
        "initial_validation_loss":
            history["val_cross_entropy"][0],
        "best_validation_loss":
            history["val_cross_entropy"][best - 1],
        "final_validation_loss":
            history["val_cross_entropy"][-1],
        "accuracy_gap":
            train["accuracy"] - val["accuracy"],
        "loss_gap":
            val["cross_entropy"] - train["cross_entropy"],
    }

    print("\n--- CONVERGENCE ---")

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


def resource_analysis():

    profile = profile_architecture(
        get_architecture("S009")
    )

    print("\n--- RESOURCE PROFILE ---")

    keys = (
        "parameters",
        "macs",
        "fp32_parameter_bytes",
        "int8_parameter_bytes",
        "peak_fp32_activation_bytes",
        "peak_int8_activation_bytes",
        "temporal_coverage_ms",
    )

    for key in keys:
        print(f"{key}: {profile[key]}")

    print(
        "MACs per second at 10 Hz:",
        profile["macs"] * 10,
    )

    return profile


def check_requirements(metrics):

    requirements = {
        "accuracy": (0.92, 0.95),
        "macro_f1": (0.90, 0.94),
        "yes_precision": (0.93, 0.97),
        "yes_recall": (0.93, 0.97),
        "background_recall": (0.85, 0.95),
        "false_positive_rate": (0.05, 0.02),
        "false_negative_rate": (0.07, 0.03),
    }

    results = {}

    for metric, (minimum, preferred) in requirements.items():

        value = metrics[metric]

        if metric in (
            "false_positive_rate",
            "false_negative_rate",
        ):
            passed = value <= minimum
            preferred_passed = value <= preferred

        else:
            passed = value >= minimum
            preferred_passed = value >= preferred

        results[metric] = {
            "value": value,
            "minimum_passed": bool(passed),
            "preferred_passed": bool(preferred_passed),
        }

    return results


def plot_results(rows, report, test):

    names = [r["architecture"] for r in rows]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        constrained_layout=True,
    )

    axes[0, 0].bar(
        names,
        [100 * r["accuracy"] for r in rows],
    )
    axes[0, 0].set_ylabel("Validation accuracy (%)")
    axes[0, 0].set_ylim(0, 100)

    axes[0, 1].bar(
        names,
        [r["macro_f1"] for r in rows],
    )
    axes[0, 1].set_ylabel("Macro F1")
    axes[0, 1].set_ylim(0, 1)

    for r in rows:

        axes[1, 0].scatter(
            r["parameters"],
            100 * r["accuracy"],
        )

        axes[1, 0].annotate(
            r["architecture"],
            (r["parameters"], 100 * r["accuracy"]),
            xytext=(4, 4),
            textcoords="offset points",
        )

        axes[1, 1].scatter(
            r["macs"],
            100 * r["accuracy"],
        )

        axes[1, 1].annotate(
            r["architecture"],
            (r["macs"], 100 * r["accuracy"]),
            xytext=(4, 4),
            textcoords="offset points",
        )

    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("Parameters")
    axes[1, 0].set_ylabel("Accuracy (%)")

    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("MACs")
    axes[1, 1].set_ylabel("Accuracy (%)")

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    fig.savefig(
        OUTPUT_DIR / "architecture_comparison.png",
        dpi=180,
    )

    plt.close(fig)

    # Validation versus independent test performance.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5),
        constrained_layout=True,
    )

    for ax, metrics, title in (
        (axes[0], report["validation"], "Validation"),
        (axes[1], test, "Independent test"),
    ):

        matrix = np.asarray(
            metrics["confusion_matrix"]
        )

        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "yes", "unknown", "background"
            ],
        ).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(title)

    fig.savefig(
        OUTPUT_DIR / "confusion_matrices.png",
        dpi=180,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = load_reports()

    rows = compare_architectures(reports)

    stability = reproducibility(reports)

    selected = reports[SELECTED]

    convergence = convergence_analysis(selected)

    resources = resource_analysis()

    model_path = (
        MODELS_DIR
        / "trained"
        / SELECTED
        / "best_model.keras"
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
    )

    # Evaluate the previously untouched test dataset.

    test = evaluate_model(model, "test")

    print("\n--- INDEPENDENT TEST RESULTS ---")

    print(
        f"Cross-entropy: "
        f"{test['cross_entropy']:.6f}"
    )

    for metric in METRICS:
        print(f"{metric:<24}{test[metric]:.4f}")

    print("\nConfusion matrix:")
    print(np.asarray(test["confusion_matrix"]))

    requirements = check_requirements(test)

    print("\n--- TEST REQUIREMENTS ---")

    for metric, result in requirements.items():

        status = (
            "PASS"
            if result["minimum_passed"]
            else "FAIL"
        )

        print(f"{metric:<24}{status}")

    report = {
        "selected_model": SELECTED,
        "architecture_comparison": rows,
        "regularization_comparison": {
            f"R{i}": reports[
                f"A2_R{i}_seed42"
            ]["validation"]
            for i in range(5)
        },
        "reproducibility": stability,
        "convergence": convergence,
        "resources": resources,
        "validation": selected["validation"],
        "test": test,
        "test_requirements": requirements,
        "hardware_measured": False,
    }

    with (OUTPUT_DIR / "evaluation_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    plot_results(rows, selected, test)

    print("\nEvaluation completed!")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
