import numpy as np
import tensorflow as tf

from scripts.project_paths import MODELS_DIR


MODEL_PATH = (
    MODELS_DIR / "tflite" / "S009_R4_seed42"
    / "wakeword_int8.tflite"
)

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    experimental_preserve_all_tensors=True,
    experimental_op_resolver_type=(
        tf.lite.experimental.OpResolverType.BUILTIN_REF
    ),
)

interpreter.allocate_tensors()

tensors = {
    t["index"]: t
    for t in interpreter.get_tensor_details()
}

for i, op in enumerate(interpreter._get_ops_details()):

    print(f"\n--- OP {i}: {op['op_name']} ---")

    for role in ("inputs", "outputs"):

        for index in op[role]:

            if index < 0:
                continue

            t = tensors[index]
            q = t["quantization_parameters"]

            print(f"\n{role}: Tensor {index}")
            print("Shape:", t["shape"])
            print("Type:", np.dtype(t["dtype"]).name)
            print("Scales:", q["scales"])
            print("Zero points:", q["zero_points"])
            print("Quantized axis:", q["quantized_dimension"])