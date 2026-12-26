from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "dataset" / "features"

OUTPUT_DIR = ROOT / "dataset" / "normalized"

SPLITS = ("train", "validation", "test")

CLASS_TO_ID = {
    "yes": 0,
    "unknown": 1,
    "background": 2
}

EXPECTED_COUNTS = {
    "train": 9684,
    "validation": 855,
    "test": 933
}

FEATURE_SHAPE = (49, 13, 1)

NUM_MFCC = 13

EPSILON = 1e-8


# ==========================================
# Load and verify dataset partition
# ==========================================

def load_split(split):

    path = INPUT_DIR / f"{split}.npz"

    with np.load(path, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]
        filenames = data["filenames"]

    expected_shape = (
        EXPECTED_COUNTS[split],
        *FEATURE_SHAPE
    )

    if X.shape != expected_shape:
        raise ValueError(
            f"{split}: Invalid shape {X.shape}"
        )

    if X.dtype != np.float32:
        raise ValueError(
            f"{split}: Invalid feature dtype"
        )

    if y.dtype != np.int32:
        raise ValueError(
            f"{split}: Invalid label dtype"
        )

    if y.shape != (len(X),):
        raise ValueError(
            f"{split}: Invalid label shape"
        )

    if filenames.shape != (len(X),):
        raise ValueError(
            f"{split}: Invalid filename shape"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            f"{split}: Non-finite features"
        )

    if not np.all(
        np.isin(y, list(CLASS_TO_ID.values()))
    ):
        raise ValueError(
            f"{split}: Invalid labels"
        )

    if len(set(filenames.tolist())) != len(X):
        raise ValueError(
            f"{split}: Duplicate filenames"
        )

    # Verify filename and label consistency
    for filename, label in zip(filenames, y):

        parts = Path(filename).parts

        if (
            len(parts) != 3
            or parts[0] != split
            or parts[1] not in CLASS_TO_ID
            or CLASS_TO_ID[parts[1]] != label
        ):
            raise ValueError(
                f"Incorrect label or path: {filename}"
            )

        source = (
            ROOT / "dataset" / "processed" / filename
        )

        if not source.is_file():
            raise FileNotFoundError(source)

    print(
        f"{split}: "
        f"{len(X)} recordings verified"
    )

    return X, y, filenames


# ==========================================
# Calculate training statistics
# ==========================================

def calculate_statistics(X_train):

    # Reduce recording, time and channel axes.
    # Preserve the MFCC coefficient axis.

    mean = np.mean(
        X_train,
        axis=(0, 1, 3),
        dtype=np.float64
    )

    std = np.std(
        X_train,
        axis=(0, 1, 3),
        dtype=np.float64
    )

    std = np.maximum(std, EPSILON)

    return (
        mean.astype(np.float32),
        std.astype(np.float32)
    )


# ==========================================
# Calculate affine constants
# ==========================================

def calculate_affine(mean, std):

    scale = (
        1.0 / std
    ).astype(np.float32)

    offset = (
        -mean / std
    ).astype(np.float32)

    return scale, offset


# ==========================================
# Normalize feature tensor
# ==========================================

def normalize(X, scale, offset):

    scale = scale.reshape(
        1, 1, NUM_MFCC, 1
    )

    offset = offset.reshape(
        1, 1, NUM_MFCC, 1
    )

    normalized = X * scale + offset

    normalized = normalized.astype(
        np.float32,
        copy=False
    )

    if not np.all(np.isfinite(normalized)):
        raise RuntimeError(
            "Non-finite normalized features"
        )

    return normalized


# ==========================================
# Print per-coefficient statistics
# ==========================================

def print_statistics(title, X):

    mean = np.mean(
        X,
        axis=(0, 1, 3),
        dtype=np.float64
    )

    std = np.std(
        X,
        axis=(0, 1, 3),
        dtype=np.float64
    )

    print(f"\n--- {title} ---")

    print(
        f"{'MFCC':<8}"
        f"{'Mean':>14}"
        f"{'Std':>14}"
    )

    for k in range(NUM_MFCC):

        print(
            f"C{k:<7}"
            f"{mean[k]:>14.6f}"
            f"{std[k]:>14.6f}"
        )

    print("\nMinimum:", np.min(X))
    print("Maximum:", np.max(X))

    print(
        "All values finite:",
        np.all(np.isfinite(X))
    )

    return mean, std


# ==========================================
# Save normalization parameters
# ==========================================

def save_parameters(mean, std, scale, offset):

    np.savez(
        OUTPUT_DIR / "normalization.npz",
        mean=mean,
        std=std,
        scale=scale,
        offset=offset
    )

    parameters = {
        "method": "per_coefficient_zscore",
        "statistics_source": "training_only",
        "num_coefficients": NUM_MFCC,
        "epsilon": EPSILON,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": scale.tolist(),
        "offset": offset.tolist()
    }

    with (
        OUTPUT_DIR / "normalization.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            parameters,
            file,
            indent=4
        )


# ==========================================
# Visualize coefficient statistics
# ==========================================

def plot_statistics(X_raw, X_normalized):

    raw_mean, raw_std = calculate_statistics(
        X_raw
    )

    norm_mean, norm_std = calculate_statistics(
        X_normalized
    )

    indices = np.arange(NUM_MFCC)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 8),
        layout="constrained"
    )

    axes[0, 0].bar(indices, raw_mean)

    axes[0, 0].set_title(
        "Original MFCC Means"
    )

    axes[0, 1].bar(indices, raw_std)

    axes[0, 1].set_title(
        "Original MFCC Standard Deviations"
    )

    axes[1, 0].bar(indices, norm_mean)

    axes[1, 0].set_title(
        "Normalized MFCC Means"
    )

    axes[1, 0].axhline(
        0,
        linestyle="--",
        color="red"
    )

    axes[1, 0].set_ylim(
        -0.01, 0.01
    )

    axes[1, 1].bar(indices, norm_std)

    axes[1, 1].set_title(
        "Normalized MFCC Standard Deviations"
    )

    axes[1, 1].axhline(
        1,
        linestyle="--",
        color="red"
    )

    axes[1, 1].set_ylim(0, 1.2)

    for ax in axes.flat:

        ax.set_xticks(indices)

        ax.set_xlabel(
            "MFCC coefficient"
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.savefig(
        OUTPUT_DIR / "coefficient_statistics.png",
        dpi=150
    )


# ==========================================
# Visualize coefficient distributions
# ==========================================

def plot_distributions(X_raw, X_normalized):

    selected = [0, 1, 3, 6, 9, 12]

    fig, axes = plt.subplots(
        len(selected), 2,
        figsize=(13, 13),
        layout="constrained"
    )

    for row, k in enumerate(selected):

        raw = X_raw[:, :, k, 0].ravel()

        normalized = (
            X_normalized[:, :, k, 0].ravel()
        )

        axes[row, 0].hist(
            raw,
            bins=100,
            density=True
        )

        axes[row, 0].set_title(
            f"Original C{k}"
        )

        axes[row, 1].hist(
            normalized,
            bins=100,
            density=True
        )

        axes[row, 1].set_title(
            f"Normalized C{k}"
        )

        axes[row, 1].axvline(
            0,
            color="red",
            linestyle="--"
        )

        for ax in axes[row]:

            ax.set_xlabel(
                "Coefficient value"
            )

            ax.set_ylabel("Density")

            ax.grid(alpha=0.2)

    fig.savefig(
        OUTPUT_DIR / "coefficient_distributions.png",
        dpi=150
    )


# ==========================================
# Visualize representative class samples
# ==========================================

def plot_class_samples(X_raw, X_normalized, y):

    rng = np.random.default_rng(42)

    samples = []

    for class_name, label in CLASS_TO_ID.items():

        candidates = np.flatnonzero(
            y == label
        )

        index = rng.choice(candidates)

        samples.append(
            (class_name, index)
        )

    fig, axes = plt.subplots(
        3, 2,
        figsize=(14, 9),
        layout="constrained"
    )

    raw_limit = max(
        np.max(np.abs(X_raw[i]))
        for _, i in samples
    )

    norm_limit = max(
        np.max(np.abs(X_normalized[i]))
        for _, i in samples
    )

    for row, (class_name, index) in enumerate(
        samples
    ):

        raw = X_raw[index, :, :, 0].T

        normalized = (
            X_normalized[index, :, :, 0].T
        )

        raw_image = axes[row, 0].imshow(
            raw,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-raw_limit,
            vmax=raw_limit
        )

        norm_image = axes[row, 1].imshow(
            normalized,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-norm_limit,
            vmax=norm_limit
        )

        axes[row, 0].set_title(
            f"{class_name.upper()} - Original MFCC"
        )

        axes[row, 1].set_title(
            f"{class_name.upper()} - Normalized MFCC"
        )

        for ax in axes[row]:

            ax.set_xlabel("Frame index")

            ax.set_ylabel("MFCC index")

            ax.set_yticks(
                [0, 3, 6, 9, 12]
            )

    fig.colorbar(
        raw_image,
        ax=axes[:, 0],
        label="Original coefficient"
    )

    fig.colorbar(
        norm_image,
        ax=axes[:, 1],
        label="Normalized coefficient"
    )

    fig.savefig(
        OUTPUT_DIR / "class_samples.png",
        dpi=150
    )


# ==========================================
# Main program
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Dataset feature verification")
    print("============================")

    # Load and verify all partitions
    datasets = {
        split: load_split(split)
        for split in SPLITS
    }

    X_train, y_train, _ = datasets["train"]

    # Calculate statistics using training only
    mean, std = calculate_statistics(
        X_train
    )

    scale, offset = calculate_affine(
        mean,
        std
    )

    print_statistics(
        "ORIGINAL TRAINING FEATURES",
        X_train
    )

    normalized_datasets = {}

    # Normalize and save all partitions
    for split in SPLITS:

        X, y, filenames = datasets[split]

        X_normalized = normalize(
            X,
            scale,
            offset
        )

        normalized_datasets[split] = (
            X_normalized
        )

        # Verify affine implementation
        reference = (
            X - mean.reshape(1, 1, 13, 1)
        ) / std.reshape(1, 1, 13, 1)

        difference = np.max(
            np.abs(
                reference - X_normalized
            )
        )

        verified = np.allclose(
            reference,
            X_normalized,
            atol=1e-5,
            rtol=1e-5
        )

        if not verified:
            raise RuntimeError(
                f"{split}: Affine verification failed"
            )

        norm_mean, norm_std = print_statistics(
            f"NORMALIZED {split.upper()}",
            X_normalized
        )

        print(
            "Maximum affine difference:",
            difference
        )

        print(
            "Affine implementation verified:",
            verified
        )

        if split == "train":

            mean_verified = np.allclose(
                norm_mean,
                0,
                atol=1e-5
            )

            std_verified = np.allclose(
                norm_std,
                1,
                atol=1e-5
            )

            print(
                "Zero mean verified:",
                mean_verified
            )

            print(
                "Unit variance verified:",
                std_verified
            )

            if not (
                mean_verified and std_verified
            ):
                raise RuntimeError(
                    "Training normalization failed"
                )

        output = OUTPUT_DIR / f"{split}.npz"

        np.savez(
            output,
            X=X_normalized,
            y=y,
            filenames=filenames
        )

        print("Saved:", output.name)

    # Save deployment parameters
    save_parameters(
        mean,
        std,
        scale,
        offset
    )

    print("\n--- NORMALIZATION CONSTANTS ---")

    print("Mean:", mean)
    print("Standard deviation:", std)
    print("Scale:", scale)
    print("Offset:", offset)

    print(
        "Deployment constant memory:",
        scale.nbytes + offset.nbytes,
        "bytes"
    )

    # Generate plots
    X_train_normalized = (
        normalized_datasets["train"]
    )

    plot_statistics(
        X_train,
        X_train_normalized
    )

    plot_distributions(
        X_train,
        X_train_normalized
    )

    plot_class_samples(
        X_train,
        X_train_normalized,
        y_train
    )

    print("\n============================")
    print("NORMALIZATION COMPLETE")
    print("============================")

    print("Output directory:", OUTPUT_DIR)

    plt.show()


if __name__ == "__main__":
    main()