from collections import Counter

import numpy as np
import tensorflow as tf

from scripts.project_paths import MODELS_DIR


MODEL_DIR = MODELS_DIR / "tflite" / "S009_R4_seed42"


def inspect(filename):

    path = MODEL_DIR / filename

    print("\n" + "=" * 60)
    print(filename)
    print("File size:", path.stat().st_size, "bytes")

    interpreter = tf.lite.Interpreter(
        model_path=str(path),
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType
            .BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )

    interpreter.allocate_tensors()

    tensors = interpreter.get_tensor_details()

    dtypes = Counter(
        np.dtype(t["dtype"]).name
        for t in tensors
    )

    print("\nTensor data types:")

    for dtype, count in dtypes.items():
        print(f"{dtype:<12}: {count}")

    print("\nOperators:")

    operators = Counter(
        op["op_name"]
        for op in interpreter._get_ops_details()
    )

    for op, count in operators.items():
        print(f"{op:<25}: {count}")

    if "int8" in filename:

        floating_tensors = [
            t["name"]
            for t in tensors
            if np.issubdtype(t["dtype"], np.floating)
        ]

        print("\nFloating-point tensors:", floating_tensors)

        assert not floating_tensors, (
            "Floating-point tensors detected"
        )

        print("Integer tensor verification: PASSED")

    print("\nModel graph:")

    tf.lite.experimental.Analyzer.analyze(
        model_path=str(path)
    )


if __name__ == "__main__":

    inspect("wakeword_fp32.tflite")
    inspect("wakeword_int8.tflite")