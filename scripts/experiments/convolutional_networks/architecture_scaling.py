
import json
from dataclasses import replace
from itertools import product

import matplotlib.pyplot as plt

from scripts.project_paths import RESULTS_DIR
from scripts.training.model_config import (
    ARCHITECTURES,
    profile_architecture,
)

OUTPUT_DIR = RESULTS_DIR / "architecture_design"

WIDTHS = (0.5, 0.75, 1.0, 1.5, 2.0)
DEPTHS = (2, 3, 4)
KERNELS = ((3, 3), (5, 3), (5, 5))
DOWNSAMPLING = ("standard", "early")


def scale_channels(channels, multiplier):
    # Maintain channel counts divisible by four.
    return max(4, int(round(channels * multiplier / 4)) * 4)


def generate_architecture(width, depth, kernel, downsampling):

    baseline = ARCHITECTURES["A2"]

    channels = (8, 16, 32, 32)

    strides = (
        (1, 2, 2, 1)
        if downsampling == "standard"
        else (2, 2, 1, 1)
    )

    convolutions = []

    for i in range(depth):

        template = baseline.convolutions[min(i, 2)]

        convolutions.append(
            replace(
                template,
                filters=scale_channels(channels[i], width),
                kernel_size=kernel,
                strides=(strides[i], strides[i]),
            )
        )

    return replace(
        baseline,
        convolutions=tuple(convolutions),
    )


def explore_architectures():

    results = []

    combinations = product(
        WIDTHS,
        DEPTHS,
        KERNELS,
        DOWNSAMPLING,
    )

    for i, (width, depth, kernel, downsampling) in enumerate(
        combinations
    ):

        config = generate_architecture(
            width,
            depth,
            kernel,
            downsampling,
        )

        profile = profile_architecture(config)

        results.append({
            "id": f"S{i:03d}",
            "width": width,
            "depth": depth,
            "kernel": list(kernel),
            "downsampling": downsampling,
            "channels": [
                spec.filters
                for spec in config.convolutions
            ],
            "profile": profile,
        })

    return results


def resource_vector(candidate):

    p = candidate["profile"]

    return (
        p["parameters"],
        p["macs"],
        p["int8_parameter_bytes"],
        p["peak_int8_activation_bytes"],
        -p["temporal_coverage_ms"],
    )


def dominates(a, b):

    va = resource_vector(a)
    vb = resource_vector(b)

    return (
        all(x <= y for x, y in zip(va, vb))
        and any(x < y for x, y in zip(va, vb))
    )


def pareto_front(candidates):

    return [
        candidate
        for candidate in candidates
        if not any(
            dominates(other, candidate)
            for other in candidates
            if other is not candidate
        )
    ]


def print_candidates(candidates):

    print(
        f"{'ID':<7}"
        f"{'Width':>7}"
        f"{'Depth':>7}"
        f"{'Kernel':>9}"
        f"{'Sampling':>12}"
        f"{'Params':>10}"
        f"{'MACs':>12}"
        f"{'Act KiB':>10}"
        f"{'RF ms':>8}"
    )

    print("-" * 82)

    for candidate in candidates:

        p = candidate["profile"]

        kernel = "x".join(
            map(str, candidate["kernel"])
        )

        print(
            f"{candidate['id']:<7}"
            f"{candidate['width']:>7.2f}"
            f"{candidate['depth']:>7}"
            f"{kernel:>9}"
            f"{candidate['downsampling']:>12}"
            f"{p['parameters']:>10,}"
            f"{p['macs']:>12,}"
            f"{p['peak_int8_activation_bytes'] / 1024:>10.2f}"
            f"{p['temporal_coverage_ms']:>8}"
        )


def plot_results(results, front):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        constrained_layout=True,
    )

    for ax, metric, ylabel in (
        (axes[0], "parameters", "Parameters"),
        (axes[1], "peak_int8_activation_bytes", "Activation bytes"),
    ):

        ax.scatter(
            [r["profile"]["macs"] for r in results],
            [r["profile"][metric] for r in results],
            alpha=0.3,
            label="All candidates",
        )

        ax.scatter(
            [r["profile"]["macs"] for r in front],
            [r["profile"][metric] for r in front],
            marker="x",
            label="Pareto candidates",
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("MACs per inference")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.2)

    path = OUTPUT_DIR / "architecture_scaling.png"

    fig.savefig(path, dpi=180)

    print("Saved:", path)


def main():

    print("TinyML Architecture Scaling")
    print("===========================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = explore_architectures()

    assert len(results) == 90

    # Verify that the original A2 architecture is reproduced.
    reference = profile_architecture(ARCHITECTURES["A2"])

    reproduced = profile_architecture(
        generate_architecture(1.0, 3, (3, 3), "standard")
    )

    for key in (
        "parameters",
        "macs",
        "int8_parameter_bytes",
        "peak_int8_activation_bytes",
        "temporal_coverage_ms",
    ):
        assert reference[key] == reproduced[key], key

    print("A2 regression: passed")

    # Analytical Pareto analysis.
    front = pareto_front(results)

    front.sort(
        key=lambda r: r["profile"]["macs"]
    )

    print("\nGenerated architectures:", len(results))
    print("Pareto candidates:", len(front))

    print("\n--- Pareto Candidates ---")

    print_candidates(front)

    report = {
        "total_candidates": len(results),
        "pareto_candidates": len(front),
        "candidates": results,
        "pareto_front": front,
        "models_trained": False,
        "hardware_measured": False,
    }

    path = OUTPUT_DIR / "architecture_scaling.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nSaved:", path)

    plot_results(results, front)

    print("\nArchitecture scaling completed!")

    plt.show()


if __name__ == "__main__":
    main()
