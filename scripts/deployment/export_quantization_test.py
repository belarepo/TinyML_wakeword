import numpy as np
import tensorflow as tf

from scripts.project_paths import (
    ROOT,
    MODELS_DIR,
    NORMALIZED_DIR,
)

from scripts.deployment.export_fft_test import export_array


OUTPUT_DIR = (
    ROOT / "firmware" / "tests" / "test_quantization"
)

OUTPUT_PATH = OUTPUT_DIR / "quantization_test_data.h"

MODEL_PATH = (
    MODELS_DIR / "tflite" / "S009_R4_seed42"
    / "wakeword_int8.tflite"
)


def main():

    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH)
    )

    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]

    input_scale, zero_point = inp["quantization"]

    assert inp["dtype"] == np.int8
    assert input_scale > 0

    with np.load(
        NORMALIZED_DIR / "normalization.npz"
    ) as data:

        scale = data["scale"].astype(np.float32)
        offset = data["offset"].astype(np.float32)

    with np.load(
        ROOT / "dataset" / "features" / "validation.npz"
    ) as data:

        X = data["X"]
        y = data["y"]

    rng = np.random.default_rng(42)

    samples = {
        "zero": np.zeros(13),
        "silence": np.array(
            [-145.62827] + [0.0] * 12
        ),
        "positive": np.full(13, 1000.0),
        "negative": np.full(13, -1000.0),
        "random_input": rng.normal(0, 10, 13),
    }

    for label, name in enumerate(
        ("yes", "unknown", "background")
    ):

        index = rng.choice(
            np.flatnonzero(y == label)
        )

        samples[name] = X[index, 24].reshape(13)

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"constexpr float INPUT_SCALE = {input_scale:.9e}f;",
        f"constexpr int INPUT_ZERO_POINT = {zero_point};",
        "",
    ]

    for name, sample in samples.items():

        raw = np.asarray(sample, dtype=np.float32)

        normalized = raw * scale + offset

        quantized = np.clip(
            np.rint(normalized / np.float32(input_scale))
            + zero_point,
            -128,
            127,
        ).astype(np.int8)

        lines.extend(
            export_array(f"{name}_raw", raw)
        )

        lines.extend(
            export_array(
                f"{name}_normalized",
                normalized,
            )
        )

        values = ", ".join(map(str, quantized))

        lines.append(
            f"static const int8_t "
            f"{name}_quantized[13] = {{{values}}};"
        )

        lines.append("")

        print(f"{name:<15} {quantized}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nInput scale:", input_scale)
    print("Zero point:", zero_point)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()