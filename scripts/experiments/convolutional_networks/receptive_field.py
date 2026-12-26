from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt

from scripts.project_paths import RESULTS_DIR


INPUT_SHAPE = (49, 13)

FRAME_DURATION_MS = 30
FRAME_STEP_MS = 20


# ==========================================
# Layer configuration
# ==========================================

@dataclass(frozen=True)
class LayerSpec:

    name: str
    kernel: tuple
    stride: tuple = (1, 1)
    padding: str = "SAME"
    dilation: tuple = (1, 1)


# ==========================================
# Receptive field calculation
# ==========================================

def analyze_receptive_field(
    layers,
    input_shape=INPUT_SHAPE
):

    shape = np.array(input_shape, dtype=int)

    receptive_field = np.ones(2, dtype=int)
    jump = np.ones(2, dtype=int)

    # Coordinates of the first receptive field
    # center in original input positions.

    center = np.zeros(2, dtype=np.float64)

    history = [{
        "name": "Input",
        "shape": tuple(shape),
        "rf": tuple(receptive_field),
        "jump": tuple(jump),
        "center": tuple(center),
        "padding_before": (0, 0),
        "padding_after": (0, 0)
    }]

    for layer in layers:

        kernel = np.array(layer.kernel, dtype=int)
        stride = np.array(layer.stride, dtype=int)
        dilation = np.array(layer.dilation, dtype=int)

        if (
            np.any(kernel <= 0)
            or np.any(stride <= 0)
            or np.any(dilation <= 0)
        ):
            raise ValueError("Invalid layer geometry")

        effective_kernel = (
            1 + (kernel - 1) * dilation
        )

        padding = layer.padding.upper()

        if padding == "SAME":

            output_shape = (
                shape + stride - 1
            ) // stride

            total_padding = np.maximum(
                (output_shape - 1) * stride
                + effective_kernel
                - shape,
                0
            )

            padding_before = total_padding // 2

            padding_after = (
                total_padding - padding_before
            )

        elif padding == "VALID":

            output_shape = (
                shape - effective_kernel
            ) // stride + 1

            padding_before = np.zeros(2, dtype=int)
            padding_after = np.zeros(2, dtype=int)

        else:

            raise ValueError("Invalid padding")

        if np.any(output_shape <= 0):
            raise ValueError("Invalid output shape")

        center = center + (
            (effective_kernel - 1) / 2
            - padding_before
        ) * jump

        receptive_field = (
            receptive_field
            + (effective_kernel - 1) * jump
        )

        jump = jump * stride

        shape = output_shape

        history.append({
            "name": layer.name,
            "shape": tuple(shape),
            "rf": tuple(receptive_field),
            "jump": tuple(jump),
            "center": tuple(center),
            "padding_before": tuple(padding_before),
            "padding_after": tuple(padding_after)
        })

    return history


# ==========================================
# Temporal coverage
# ==========================================

def audio_coverage(num_frames):

    return (
        FRAME_DURATION_MS
        + (num_frames - 1) * FRAME_STEP_MS
    )


# ==========================================
# Receptive field coordinates
# ==========================================

def receptive_field_bounds(
    layer_info,
    position
):

    position = np.array(position)

    shape = np.array(layer_info["shape"])

    if (
        np.any(position < 0)
        or np.any(position >= shape)
    ):
        raise ValueError("Invalid output position")

    center = (
        np.array(layer_info["center"])
        + position * np.array(layer_info["jump"])
    )

    radius = (
        np.array(layer_info["rf"]) - 1
    ) / 2

    lower = np.rint(
        center - radius
    ).astype(int)

    upper = np.rint(
        center + radius
    ).astype(int)

    return lower, upper


# ==========================================
# Exact spatial support
# ==========================================

def exact_support(
    layers,
    position,
    input_shape=INPUT_SHAPE
):

    history = analyze_receptive_field(
        layers,
        input_shape
    )

    position = tuple(position)

    final_shape = history[-1]["shape"]

    if any(
        p < 0 or p >= n
        for p, n in zip(position, final_shape)
    ):
        raise ValueError("Invalid output position")

    positions = {position}

    # Trace valid spatial connections backward
    # through every layer.

    for index in reversed(range(len(layers))):

        layer = layers[index]

        previous_shape = history[index]["shape"]

        padding = history[index + 1][
            "padding_before"
        ]

        kh, kw = layer.kernel
        sh, sw = layer.stride
        dh, dw = layer.dilation

        previous_positions = set()

        for row, col in positions:

            for i in range(kh):

                for j in range(kw):

                    r = (
                        row * sh
                        - padding[0]
                        + i * dh
                    )

                    c = (
                        col * sw
                        - padding[1]
                        + j * dw
                    )

                    if (
                        0 <= r < previous_shape[0]
                        and 0 <= c < previous_shape[1]
                    ):

                        previous_positions.add(
                            (r, c)
                        )

        positions = previous_positions

    mask = np.zeros(
        input_shape,
        dtype=bool
    )

    for row, col in positions:

        mask[row, col] = True

    return mask


# ==========================================
# Architecture definitions
# ==========================================

def create_architectures():

    return {

        "Standard CNN": [

            LayerSpec("Conv 1", (3, 3)),
            LayerSpec("Conv 2", (3, 3)),
            LayerSpec("Conv 3", (3, 3))
        ],

        "Strided CNN": [

            LayerSpec("Conv 1", (3, 3)),

            LayerSpec(
                "Conv 2",
                (3, 3),
                (2, 2)
            ),

            LayerSpec(
                "Conv 3",
                (3, 3),
                (2, 2)
            )
        ],

        "Large-kernel CNN": [

            LayerSpec("Conv 1", (5, 5)),

            LayerSpec(
                "Conv 2",
                (5, 5),
                (2, 2)
            ),

            LayerSpec(
                "Conv 3",
                (5, 5),
                (2, 2)
            )
        ],

        "Deeper CNN": [

            LayerSpec("Conv 1", (3, 3)),

            LayerSpec(
                "Conv 2",
                (3, 3),
                (2, 2)
            ),

            LayerSpec(
                "Conv 3",
                (3, 3),
                (2, 2)
            ),

            LayerSpec("Conv 4", (3, 3))
        ],

        "Dilated CNN": [

            LayerSpec("Conv 1", (3, 3)),

            LayerSpec(
                "Conv 2",
                (3, 3),
                dilation=(2, 2)
            ),

            LayerSpec(
                "Conv 3",
                (3, 3),
                dilation=(4, 4)
            )
        ],

        "Pooling CNN": [

            LayerSpec("Conv 1", (3, 3)),

            LayerSpec(
                "Pool 1",
                (2, 2),
                (2, 2)
            ),

            LayerSpec("Conv 2", (3, 3)),

            LayerSpec(
                "Pool 2",
                (2, 2),
                (2, 2)
            ),

            LayerSpec("Conv 3", (3, 3))
        ]
    }


# ==========================================
# Manual verification
# ==========================================

def verify_manual(architectures):

    print("\n--- Manual Verification ---")

    expected = {

        "Standard CNN": (7, 7),
        "Strided CNN": (9, 9),
        "Large-kernel CNN": (17, 17),
        "Deeper CNN": (17, 17),
        "Dilated CNN": (15, 15),
        "Pooling CNN": (18, 18)
    }

    for name, layers in architectures.items():

        history = analyze_receptive_field(layers)

        actual = history[-1]["rf"]

        assert actual == expected[name], (
            name, actual, expected[name]
        )

        print(f"{name:<22}: {actual} passed")

    print("Manual verification passed!")


# ==========================================
# Architecture analysis
# ==========================================

def print_analysis(architectures):

    print("\n--- Architecture Analysis ---")

    for name, layers in architectures.items():

        print(f"\n{name}")

        history = analyze_receptive_field(layers)

        print(
            f"{'Layer':<12}"
            f"{'Output':<14}"
            f"{'RF':<14}"
            f"{'Jump':<12}"
            f"{'Audio(ms)':>10}"
        )

        print("-" * 62)

        for item in history:

            duration = audio_coverage(
                item["rf"][0]
            )

            print(
                f"{item['name']:<12}"
                f"{str(item['shape']):<14}"
                f"{str(item['rf']):<14}"
                f"{str(item['jump']):<12}"
                f"{duration:>10}"
            )


# ==========================================
# TensorFlow spatial support
# ==========================================

def tensorflow_support(
    layers,
    position,
    input_shape=INPUT_SHAPE
):

    import tensorflow as tf

    inputs = tf.Variable(
        tf.ones(
            (1, *input_shape, 1),
            dtype=tf.float32
        )
    )

    with tf.GradientTape() as tape:

        output = inputs

        for layer in layers:

            if layer.name.startswith("Pool"):

                # Average pooling exposes all valid
                # window connections to gradients.

                output = tf.nn.avg_pool2d(
                    output,
                    ksize=layer.kernel,
                    strides=layer.stride,
                    padding=layer.padding
                )

            else:

                # Positive unit weights avoid
                # cancellation of gradient paths.

                kernel = tf.ones(
                    (*layer.kernel, 1, 1),
                    dtype=tf.float32
                )

                output = tf.nn.conv2d(
                    output,
                    kernel,
                    strides=[
                        1,
                        *layer.stride,
                        1
                    ],
                    padding=layer.padding,
                    dilations=[
                        1,
                        *layer.dilation,
                        1
                    ]
                )

        row, col = position

        selected = output[0, row, col, 0]

    gradient = tape.gradient(
        selected,
        inputs
    ).numpy()[0, :, :, 0]

    return gradient != 0, gradient


# ==========================================
# TensorFlow verification
# ==========================================

def verify_tensorflow(architectures):

    print("\n--- TensorFlow Verification ---")

    total_cases = 0

    for name, layers in architectures.items():

        history = analyze_receptive_field(layers)

        H, W = history[-1]["shape"]

        positions = [

            (0, 0),

            (0, W - 1),

            (H // 2, W // 2),

            (H - 1, 0),

            (H - 1, W - 1)
        ]

        for position in positions:

            expected = exact_support(
                layers,
                position
            )

            actual, _ = tensorflow_support(
                layers,
                position
            )

            np.testing.assert_array_equal(
                expected,
                actual
            )

            total_cases += 1

        print(
            f"{name:<22}: "
            f"{len(positions)} cases passed"
        )

    print("Total test cases:", total_cases)

    print("TensorFlow verification passed!")


# ==========================================
# Boundary analysis
# ==========================================

def boundary_experiment(layers):

    print("\n--- Boundary Analysis ---")

    history = analyze_receptive_field(layers)

    final = history[-1]

    H, W = final["shape"]

    positions = {

        "Top-left": (0, 0),

        "Center": (H // 2, W // 2),

        "Bottom-right": (H - 1, W - 1)
    }

    for name, position in positions.items():

        lower, upper = receptive_field_bounds(
            final,
            position
        )

        mask = exact_support(
            layers,
            position
        )

        active_frames = np.flatnonzero(
            np.any(mask, axis=1)
        )

        active_coefficients = np.flatnonzero(
            np.any(mask, axis=0)
        )

        print(f"\n{name}")

        print("Output position:", position)

        print(
            "Nominal bounds:",
            tuple(lower),
            tuple(upper)
        )

        print(
            "Valid temporal frames:",
            len(active_frames)
        )

        print(
            "Valid MFCC coefficients:",
            len(active_coefficients)
        )

        print(
            "Actual input positions:",
            np.count_nonzero(mask)
        )

        if len(active_frames):

            temporal_span = (
                active_frames[-1]
                - active_frames[0]
                + 1
            )

            print(
                "Actual audio span:",
                audio_coverage(temporal_span),
                "ms"
            )


# ==========================================
# Visualization
# ==========================================

def plot_results(architectures):

    output_dir = (
        RESULTS_DIR / "cnn_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # Architecture comparison
    # --------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
        constrained_layout=True
    )

    for ax, (name, layers) in zip(
        axes.flat,
        architectures.items()
    ):

        history = analyze_receptive_field(
            layers
        )

        H, W = history[-1]["shape"]

        position = (H // 2, W // 2)

        mask = exact_support(
            layers,
            position
        )

        ax.imshow(
            mask.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        rf = history[-1]["rf"]

        ax.set_title(
            f"{name}\n"
            f"RF={rf}, "
            f"{audio_coverage(rf[0])} ms"
        )

        ax.set_xlabel("Temporal frame")
        ax.set_ylabel("MFCC coefficient")

    fig.suptitle(
        "Receptive Field Architecture Comparison"
    )

    path = (
        output_dir
        / "receptive_field_comparison.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("\nSaved:", path)

    # --------------------------------------
    # Boundary and gradient visualization
    # --------------------------------------

    layers = architectures["Strided CNN"]

    history = analyze_receptive_field(layers)

    H, W = history[-1]["shape"]

    positions = [

        (0, 0),

        (H // 2, W // 2),

        (H - 1, W - 1)
    ]

    names = [

        "Top-left",

        "Center",

        "Bottom-right"
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 7),
        constrained_layout=True
    )

    for col, (name, position) in enumerate(
        zip(names, positions)
    ):

        mask, gradient = tensorflow_support(
            layers,
            position
        )

        axes[0, col].imshow(
            mask.T,
            origin="lower",
            aspect="auto",
            cmap="Blues",
            interpolation="nearest",
            vmin=0,
            vmax=1
        )

        axes[0, col].set_title(
            f"{name}: Spatial support"
        )

        normalized = (
            gradient
            / max(float(gradient.max()), 1e-8)
        )

        axes[1, col].imshow(
            normalized.T,
            origin="lower",
            aspect="auto",
            cmap="inferno",
            interpolation="nearest",
            vmin=0,
            vmax=1
        )

        axes[1, col].set_title(
            "Normalized gradient magnitude"
        )

        for row in range(2):

            axes[row, col].set_xlabel(
                "Temporal frame"
            )

            axes[row, col].set_ylabel(
                "MFCC coefficient"
            )

    fig.suptitle(
        "Receptive Field Boundary Effects"
    )

    path = (
        output_dir
        / "receptive_field_boundaries.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", path)

    plt.show()


# ==========================================
# Main
# ==========================================

def main():

    print("Receptive Field Experiment")
    print("==========================")

    architectures = create_architectures()

    verify_manual(architectures)

    print_analysis(architectures)

    verify_tensorflow(architectures)

    boundary_experiment(
        architectures["Strided CNN"]
    )

    print("\nAll receptive field tests passed!")

    plot_results(architectures)


if __name__ == "__main__":
    main()