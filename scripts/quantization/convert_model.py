import json

import numpy as np
import tensorflow as tf

from sklearn.metrics import confusion_matrix, f1_score

from scripts.project_paths import MODELS_DIR, RESULTS_DIR
from scripts.training.dataset_loader import load_split


RUN = "S009_R4_seed42"
SEED = 42

MODEL_PATH = (
    MODELS_DIR / "trained" / RUN / "best_model.keras"
)

OUTPUT_DIR = MODELS_DIR / "tflite" / RUN
RESULT_DIR = RESULTS_DIR / "quantization" / RUN

SAMPLES_PER_CLASS = 100


def representative_dataset():

    X, y = load_split("train")

    rng = np.random.default_rng(SEED)

    indices = np.concatenate([
        rng.choice(
            np.flatnonzero(y == label),
            SAMPLES_PER_CLASS,
            replace=False,
        )
        for label in range(3)
    ])

    rng.shuffle(indices)

    for i in indices:
        yield [X[i:i + 1].astype(np.float32)]


def convert_fp32(model):

    converter = tf.lite.TFLiteConverter.from_keras_model(
        model
    )

    return converter.convert()


def convert_int8(model):

    converter = tf.lite.TFLiteConverter.from_keras_model(
        model
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter.representative_dataset = (
        representative_dataset
    )

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    converter._experimental_disable_per_channel_quantization_for_dense_layers = True

    return converter.convert()


def evaluate_predictions(y, logits):

    predictions = np.argmax(logits, axis=1)

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2],
    )

    tp = int(cm[0, 0])
    fn = int(cm[0, 1:].sum())
    fp = int(cm[1:, 0].sum())
    tn = int(cm[1:, 1:].sum())

    return {
        "accuracy": float(np.mean(y == predictions)),
        "macro_f1": float(
            f1_score(y, predictions, average="macro")
        ),
        "yes_precision": tp / max(tp + fp, 1),
        "yes_recall": tp / (tp + fn),
        "background_recall": float(
            cm[2, 2] / cm[2].sum()
        ),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "binary_accuracy": (tp + tn) / len(y),
        "confusion_matrix": cm.tolist(),
    }


def run_tflite(model_bytes, X, integer=False):

    interpreter = tf.lite.Interpreter(
        model_content=model_bytes,
        num_threads=1,
    )

    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    input_scale, input_zero = inp["quantization"]
    output_scale, output_zero = out["quantization"]

    expected_dtype = np.int8 if integer else np.float32

    assert inp["dtype"] == expected_dtype
    assert out["dtype"] == expected_dtype

    assert tuple(inp["shape"]) == (1, 49, 13, 1)
    assert tuple(out["shape"]) == (1, 3)

    if integer:
        assert input_scale > 0
        assert output_scale > 0

    print("\nInput shape:", inp["shape"])
    print("Input dtype:", inp["dtype"])
    print("Input scale:", input_scale)
    print("Input zero-point:", input_zero)

    print("Output shape:", out["shape"])
    print("Output dtype:", out["dtype"])
    print("Output scale:", output_scale)
    print("Output zero-point:", output_zero)

    results = []
    clipped = 0

    for sample in X:

        data = sample[np.newaxis]

        if integer:

            data = np.rint(
                data / input_scale
            ) + input_zero

            clipped += int(
                np.count_nonzero(
                    (data < -128) | (data > 127)
                )
            )

            data = np.clip(
                data, -128, 127
            ).astype(np.int8)

        interpreter.set_tensor(
            inp["index"],
            data,
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            out["index"]
        )

        if integer:

            output = (
                output.astype(np.float32)
                - output_zero
            ) * output_scale

        results.append(output[0])

    logits = np.asarray(results)

    assert np.all(np.isfinite(logits))

    metadata = {
        "input_shape": inp["shape"].tolist(),
        "output_shape": out["shape"].tolist(),
        "input_dtype": np.dtype(inp["dtype"]).name,
        "output_dtype": np.dtype(out["dtype"]).name,
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero),
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero),
        "input_clipping_fraction": clipped / X.size,
    }

    return logits, metadata


def print_results(results):

    print("\n--- PERFORMANCE COMPARISON ---")

    print(
        f"{'Metric':<25}"
        f"{'Keras':>10}"
        f"{'FP32':>10}"
        f"{'INT8':>10}"
    )

    for metric in (
        "accuracy",
        "macro_f1",
        "yes_precision",
        "yes_recall",
        "background_recall",
        "false_positive_rate",
        "false_negative_rate",
        "binary_accuracy",
    ):

        print(
            f"{metric:<25}"
            f"{results['keras'][metric]:>10.4f}"
            f"{results['fp32'][metric]:>10.4f}"
            f"{results['int8'][metric]:>10.4f}"
        )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("TFLite Conversion and INT8 Quantization")
    print("=======================================")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    print("Selected model:", RUN)

    print("\nConverting FP32 model...")

    fp32 = convert_fp32(model)

    fp32_path = OUTPUT_DIR / "wakeword_fp32.tflite"
    fp32_path.write_bytes(fp32)

    print("\nConverting INT8 model...")

    int8 = convert_int8(model)

    int8_path = OUTPUT_DIR / "wakeword_int8.tflite"
    int8_path.write_bytes(int8)

    print("\n--- MODEL STORAGE ---")

    print("Keras:", MODEL_PATH.stat().st_size, "bytes")
    print("FP32 TFLite:", len(fp32), "bytes")
    print("INT8 TFLite:", len(int8), "bytes")

    reduction = 1 - len(int8) / len(fp32)

    print(f"Size reduction: {reduction:.2%}")

    X, y = load_split("test")

    keras_logits = model.predict(
        X,
        batch_size=32,
        verbose=0,
    )

    print("\n--- FP32 INFERENCE ---")

    fp32_logits, fp32_metadata = run_tflite(
        fp32, X
    )

    print("\n--- INT8 INFERENCE ---")

    int8_logits, int8_metadata = run_tflite(
        int8, X, integer=True
    )

    results = {
        "keras": evaluate_predictions(y, keras_logits),
        "fp32": evaluate_predictions(y, fp32_logits),
        "int8": evaluate_predictions(y, int8_logits),
    }

    print_results(results)

    fp32_error = float(
        np.max(np.abs(keras_logits - fp32_logits))
    )

    int8_error = float(
        np.mean(np.abs(keras_logits - int8_logits))
    )

    agreement = float(np.mean(
        np.argmax(keras_logits, axis=1)
        == np.argmax(int8_logits, axis=1)
    ))

    accuracy_drop = (
        results["keras"]["accuracy"]
        - results["int8"]["accuracy"]
    )

    print("\n--- QUANTIZATION ANALYSIS ---")

    print("FP32 maximum logit error:", fp32_error)
    print("INT8 mean logit error:", int8_error)
    print(f"Prediction agreement: {agreement:.2%}")
    print(f"Accuracy drop: {100 * accuracy_drop:.3f} pp")

    print(
        "Input clipping:",
        f"{int8_metadata['input_clipping_fraction']:.5%}",
    )

    print("\nINT8 confusion matrix:")

    print(
        np.asarray(
            results["int8"]["confusion_matrix"]
        )
    )

    report = {
        "model": RUN,
        "representative_samples": 300,
        "fp32_bytes": len(fp32),
        "int8_bytes": len(int8),
        "size_reduction": reduction,
        "fp32_metadata": fp32_metadata,
        "int8_metadata": int8_metadata,
        "fp32_max_error": fp32_error,
        "int8_mean_error": int8_error,
        "prediction_agreement": agreement,
        "accuracy_drop": accuracy_drop,
        "results": results,
    }

    with (RESULT_DIR / "quantization_results.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nSaved:", fp32_path)
    print("Saved:", int8_path)

    print("\nConversion completed!")


if __name__ == "__main__":
    main()