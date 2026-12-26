import numpy as np
import tensorflow as tf

from scripts.project_paths import ROOT, MODELS_DIR
from scripts.training.dataset_loader import load_split


MODEL_PATH = (
    MODELS_DIR / "tflite" / "S009_R4_seed42"
    / "wakeword_int8.tflite"
)

OUTPUT_PATH = (
    ROOT / "firmware" / "wakeword"
    / "test_vectors.h"
)

CLASS_NAMES = ("yes", "unknown", "background")
SAMPLES_PER_CLASS = 3


def main():

    X, y = load_split("validation")

    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType
            .BUILTIN_REF
            ),
    )

    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    scale, zero_point = inp["quantization"]

    rng = np.random.default_rng(42)

    indices = np.concatenate([
        rng.choice(
            np.flatnonzero(y == label),
            SAMPLES_PER_CLASS,
            replace=False,
        )
        for label in range(3)
    ])

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        "constexpr int NUM_TESTS = 9;",
        "constexpr int INPUT_SIZE = 637;",
        "constexpr int OUTPUT_SIZE = 3;",
        "",
        "struct TestVector {",
        "    int8_t input[INPUT_SIZE];",
        "    int8_t expected[OUTPUT_SIZE];",
        "    uint8_t label;",
        "};",
        "",
        "const TestVector test_vectors[NUM_TESTS] = {",
    ]

    for i, index in enumerate(indices):

        sample = X[index:index + 1]

        quantized = np.clip(
            np.rint(sample / scale) + zero_point,
            -128,
            127,
        ).astype(np.int8)

        interpreter.set_tensor(
            inp["index"], quantized
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            out["index"]
        ).flatten()

        prediction = int(np.argmax(output))
        label = int(y[index])

        lines.append("    {")
        lines.append("        {")

        values = quantized.flatten()

        for start in range(0, len(values), 16):

            chunk = values[start:start + 16]

            lines.append(
                "            "
                + ", ".join(map(str, chunk))
                + ","
            )

        lines.append("        },")

        lines.append(
            "        {"
            + ", ".join(map(str, output))
            + "},"
        )

        lines.append(f"        {label}")
        lines.append("    },")

        print(
            f"Test {i}: "
            f"label={CLASS_NAMES[label]}, "
            f"prediction={CLASS_NAMES[prediction]}, "
            f"output={output.tolist()}"
        )

    lines.append("};")

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nExported:", OUTPUT_PATH)


if __name__ == "__main__":
    main()