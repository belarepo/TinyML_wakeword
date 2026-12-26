from pathlib import Path
import numpy as np
import tensorflow as tf

from scipy.io import wavfile

from scripts.project_paths import (
    FIRMWARE_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    FEATURES_DIR,
    NORMALIZED_DIR,
)

from scripts.features.mfcc_extractor import MFCCExtractor


OUTPUT_DIR = FIRMWARE_DIR / "tests" / "test_pipeline"
OUTPUT_PATH = OUTPUT_DIR / "pipeline_data.h"

MODEL_PATH = (
    MODELS_DIR / "tflite" / "S009_R4_seed42"
    / "wakeword_int8.tflite"
)

CLASSES = ("yes", "unknown", "background")


def export_array(name, values, dtype):

    values = np.asarray(values).flatten()

    lines = [
        f"alignas(16) static const {dtype} "
        f"{name}[{len(values)}] = {{"
    ]

    for i in range(0, len(values), 12):

        chunk = values[i:i + 12]

        if dtype == "float":
            text = ", ".join(
                f"{float(v):.9e}f" for v in chunk
            )
        else:
            text = ", ".join(
                str(int(v)) for v in chunk
            )

        lines.append("    " + text + ",")

    lines.extend(["};", ""])

    return lines


def main():

    extractor = MFCCExtractor()

    with np.load(
        FEATURES_DIR / "validation.npz",
        allow_pickle=False,
    ) as data:

        X = data["X"]
        y = data["y"]
        filenames = data["filenames"]

    with np.load(
        NORMALIZED_DIR / "validation.npz"
    ) as data:

        X_normalized = data["X"]

        assert np.array_equal(y, data["y"])

    with np.load(
        NORMALIZED_DIR / "normalization.npz"
    ) as data:

        scale = data["scale"].astype(np.float32)
        offset = data["offset"].astype(np.float32)

    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_REF
        ),
    )

    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    input_scale, zero_point = inp["quantization"]

    assert inp["dtype"] == np.int8
    assert out["dtype"] == np.int8
    assert input_scale > 0

    rng = np.random.default_rng(42)

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
    ]

    print("End-to-End Reference Generation")
    print("================================")

    for label, name in enumerate(CLASSES):

        index = rng.choice(
            np.flatnonzero(y == label)
        )

        filename = filenames[index]

        if isinstance(filename, bytes):
            filename = filename.decode("utf-8")

        filename = Path(str(filename)).name

        path = (
            PROCESSED_DIR / "validation"
            / name / filename
        )

        sample_rate, audio = wavfile.read(path)

        raw = extractor.extract(audio, sample_rate)

        stored = X[index].reshape(49, 13)

        raw_error = np.max(
            np.abs(raw - stored)
        )

        assert raw_error <= 1e-4, (
            f"Raw feature mismatch: {path}"
        )

        normalized = raw * scale + offset

        norm_error = np.max(np.abs(
            normalized
            - X_normalized[index].reshape(49, 13)
        ))

        assert norm_error <= 1e-4, (
            f"Normalized feature mismatch: {path}"
        )

        quantized = np.clip(
            np.rint(
                normalized / np.float32(input_scale)
            ) + zero_point,
            -128,
            127,
        ).astype(np.int8)

        interpreter.set_tensor(
            inp["index"],
            quantized.reshape(1, 49, 13, 1)
        )

        interpreter.invoke()

        logits = interpreter.get_tensor(
            out["index"]
        ).flatten()

        prediction = int(np.argmax(logits))

        print(f"\nClass: {name}")
        print("File:", filename)
        print("Raw reference error:", raw_error)
        print("Normalized reference error:", norm_error)
        print("INT8 logits:", logits)
        print("Prediction:", CLASSES[prediction])

        lines.extend(
            export_array(f"{name}_audio", audio, "int16_t")
        )

        lines.extend(
            export_array(f"{name}_raw", raw, "float")
        )

        lines.extend(
            export_array(
                f"{name}_normalized",
                normalized,
                "float",
            )
        )

        lines.extend(
            export_array(
                f"{name}_quantized",
                quantized,
                "int8_t",
            )
        )

        lines.extend(
            export_array(
                f"{name}_logits",
                logits,
                "int8_t",
            )
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # Generate model directly from the selected TFLite file.

    model_bytes = MODEL_PATH.read_bytes()

    model_lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
    ]

    model_lines.extend(
        export_array(
            "g_model",
            np.frombuffer(model_bytes, dtype=np.uint8),
            "uint8_t",
        )
    )

    (OUTPUT_DIR / "pipeline_model.h").write_text(
        "\n".join(model_lines),
        encoding="utf-8",
    )

    print("\nAll Python reference checks passed!")
    print("Output:", OUTPUT_PATH)
    print("Model bytes:", len(model_bytes))


if __name__ == "__main__":
    main()