import numpy as np

from scripts.project_paths import NORMALIZED_DIR

from scripts.experiments.neural_networks.forward_propagation import (
    create_demo_network,
    create_mfcc_network,
)

from scripts.experiments.neural_networks.activation_functions import (
    relu,
)

from scripts.experiments.neural_networks.loss_functions import (
    softmax,
    sparse_cross_entropy,
)


# ==========================================
# ReLU derivative
# ==========================================

def relu_derivative(z):

    return (z > 0).astype(np.float32)


# ==========================================
# Forward propagation with training cache
# ==========================================

def forward_with_cache(network, inputs):

    activation = np.asarray(
        inputs,
        dtype=np.float32
    )

    activation = np.atleast_2d(activation)

    caches = []

    for layer in network.layers:

        z = (
            activation @ layer.weights
            + layer.biases
        )

        caches.append({
            "inputs": activation,
            "pre_activation": z,
        })

        if layer.activation is None:
            activation = z

        elif layer.activation is relu:
            activation = relu(z)

        else:
            raise ValueError(
                "Unsupported activation"
            )

    return activation, caches


# ==========================================
# Softmax cross-entropy gradient
# ==========================================

def output_gradient(logits, labels):

    labels = np.asarray(
        labels,
        dtype=np.int64
    ).reshape(-1)

    probabilities = softmax(logits)

    gradient = probabilities.copy()

    batch_size = labels.size

    gradient[
        np.arange(batch_size),
        labels
    ] -= 1.0

    gradient /= batch_size

    return gradient


# ==========================================
# Dense layer backward propagation
# ==========================================

def dense_backward(inputs, weights, gradient):

    weight_gradient = (
        inputs.T @ gradient
    )

    bias_gradient = np.sum(
        gradient,
        axis=0
    )

    input_gradient = (
        gradient @ weights.T
    )

    return (
        weight_gradient,
        bias_gradient,
        input_gradient
    )


# ==========================================
# Complete network backpropagation
# ==========================================

def backward(network, caches, logits, labels):

    if network.layers[-1].activation is not None:
        raise ValueError(
            "Output layer must produce linear logits"
        )

    gradient = output_gradient(
        logits,
        labels
    )

    gradients = [None] * len(network.layers)

    for i in reversed(range(len(network.layers))):

        layer = network.layers[i]

        cache = caches[i]

        inputs = cache["inputs"]

        z = cache["pre_activation"]

        # Activation derivative
        if layer.activation is relu:

            gradient = (
                gradient * relu_derivative(z)
            )

        elif layer.activation is not None:

            raise ValueError(
                "Unsupported activation"
            )

        # Dense layer derivatives
        dW, db, dA = dense_backward(
            inputs,
            layer.weights,
            gradient
        )

        gradients[i] = {
            "weights": dW,
            "biases": db,
        }

        # Pass gradient to previous layer
        gradient = dA

    return gradients


# ==========================================
# Loss and gradient calculation
# ==========================================

def loss_and_gradients(network, inputs, labels):

    logits, caches = forward_with_cache(
        network,
        inputs
    )

    loss = sparse_cross_entropy(
        logits,
        labels
    )

    gradients = backward(
        network,
        caches,
        logits,
        labels
    )

    return loss, gradients


# ==========================================
# Gradient statistics
# ==========================================

def print_gradient_statistics(network, gradients):

    total_gradients = 0

    print("\n--- Gradient Statistics ---")

    for i, (layer, gradient) in enumerate(
        zip(network.layers, gradients)
    ):

        dW = gradient["weights"]
        db = gradient["biases"]

        assert dW.shape == layer.weights.shape
        assert db.shape == layer.biases.shape

        assert np.all(np.isfinite(dW))
        assert np.all(np.isfinite(db))

        total_gradients += dW.size + db.size

        print(f"\nLayer {i + 1}")

        print("Weight gradient shape:", dW.shape)
        print("Bias gradient shape:", db.shape)

        print(
            "Weight gradient minimum:",
            np.min(dW)
        )

        print(
            "Weight gradient maximum:",
            np.max(dW)
        )

        print(
            "Weight gradient L2 norm:",
            np.linalg.norm(dW)
        )

        print(
            "Bias gradient L2 norm:",
            np.linalg.norm(db)
        )

        print(
            "Zero weight gradients:",
            np.count_nonzero(dW == 0)
        )

    assert total_gradients == network.num_parameters

    print("\nTotal gradients:", total_gradients)

    print("All gradients finite: True")


# ==========================================
# Small demonstration network
# ==========================================

def demo_experiment():

    network = create_demo_network()

    inputs = np.array(
        [[1.2, -0.5, 0.8]],
        dtype=np.float32
    )

    labels = np.array(
        [0],
        dtype=np.int32
    )

    logits, caches = forward_with_cache(
        network,
        inputs
    )

    probabilities = softmax(logits)

    loss, gradients = loss_and_gradients(
        network,
        inputs,
        labels
    )

    print("\n--- Small Network Experiment ---")

    print("Input:", inputs)
    print("Logits:", logits)
    print("Probabilities:", probabilities)
    print("Actual label:", labels)
    print("Loss:", loss)

    print(
        "\nOutput gradient:",
        output_gradient(logits, labels)
    )

    for i, gradient in enumerate(gradients):

        print(f"\nLayer {i + 1} weight gradients:")
        print(gradient["weights"])

        print(f"\nLayer {i + 1} bias gradients:")
        print(gradient["biases"])

    # The second hidden neuron is inactive.
    # Its ReLU derivative must be zero.

    assert caches[0]["pre_activation"][0, 1] < 0

    np.testing.assert_allclose(
        gradients[0]["weights"][:, 1],
        0.0
    )

    np.testing.assert_allclose(
        gradients[0]["biases"][1],
        0.0
    )

    np.testing.assert_allclose(
        gradients[1]["weights"][1, :],
        0.0
    )

    print("\nInactive ReLU verification passed!")

    print_gradient_statistics(
        network,
        gradients
    )

    return network, inputs, labels, gradients


# ==========================================
# Numerical differentiation
# ==========================================

def numerical_gradient(
    network,
    inputs,
    labels,
    parameter,
    epsilon=1e-3
):

    gradient = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):

        original = parameter[index].copy()

        try:

            parameter[index] = original + epsilon

            positive_value = float(parameter[index])

            positive_loss = float(
                sparse_cross_entropy(
                    network.forward(inputs),
                    labels
                )
            )

            parameter[index] = original - epsilon

            negative_value = float(parameter[index])

            negative_loss = float(
                sparse_cross_entropy(
                    network.forward(inputs),
                    labels
                )
            )

            gradient[index] = (
                positive_loss - negative_loss
            ) / (
                positive_value - negative_value
            )

        finally:

            parameter[index] = original

    return gradient


# ==========================================
# Numerical gradient verification
# ==========================================

def verify_numerical_gradients(
    network,
    inputs,
    labels,
    gradients
):

    print("\n--- Numerical Gradient Verification ---")

    maximum_difference = 0.0

    for i, layer in enumerate(network.layers):

        for name in ("weights", "biases"):

            parameter = getattr(
                layer,
                name
            )

            numerical = numerical_gradient(
                network,
                inputs,
                labels,
                parameter
            )

            analytical = gradients[i][name]

            difference = np.max(
                np.abs(
                    numerical - analytical
                )
            )

            maximum_difference = max(
                maximum_difference,
                float(difference)
            )

            np.testing.assert_allclose(
                numerical,
                analytical,
                atol=3e-4,
                rtol=3e-3
            )

            print(
                f"Layer {i + 1} {name:<8}: "
                f"max difference = {difference:.8e}"
            )

    print(
        "Overall maximum difference:",
        maximum_difference
    )

    print("Numerical gradient verification passed!")


# ==========================================
# TensorFlow automatic differentiation
# ==========================================

def verify_tensorflow_gradients(
    network,
    inputs,
    labels,
    gradients
):

    import tensorflow as tf

    tf_weights = [
        tf.Variable(layer.weights)
        for layer in network.layers
    ]

    tf_biases = [
        tf.Variable(layer.biases)
        for layer in network.layers
    ]

    variables = []

    for weights, biases in zip(
        tf_weights,
        tf_biases
    ):

        variables.extend([weights, biases])

    with tf.GradientTape() as tape:

        activation = tf.convert_to_tensor(
            inputs,
            dtype=tf.float32
        )

        for i, layer in enumerate(network.layers):

            activation = (
                tf.matmul(
                    activation,
                    tf_weights[i]
                )
                + tf_biases[i]
            )

            if layer.activation is relu:

                activation = tf.nn.relu(
                    activation
                )

        losses = (
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels,
                logits=activation
            )
        )

        loss = tf.reduce_mean(losses)

    tf_gradients = tape.gradient(
        loss,
        variables
    )

    print("\n--- TensorFlow Gradient Verification ---")

    print("TensorFlow loss:", float(loss))

    maximum_difference = 0.0

    for i in range(len(network.layers)):

        references = {
            "weights": tf_gradients[2 * i].numpy(),
            "biases": tf_gradients[2 * i + 1].numpy(),
        }

        for name, reference in references.items():

            analytical = gradients[i][name]

            difference = np.max(
                np.abs(
                    analytical - reference
                )
            )

            maximum_difference = max(
                maximum_difference,
                float(difference)
            )

            np.testing.assert_allclose(
                analytical,
                reference,
                atol=1e-5,
                rtol=1e-4
            )

            print(
                f"Layer {i + 1} {name:<8}: "
                f"max difference = {difference:.8e}"
            )

    print(
        "Overall maximum difference:",
        maximum_difference
    )

    print("TensorFlow gradient verification passed!")


# ==========================================
# Real MFCC batch experiment
# ==========================================

def mfcc_experiment():

    print("\n--- Real MFCC Batch Experiment ---")

    with np.load(
        NORMALIZED_DIR / "train.npz",
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    rng = np.random.default_rng(42)

    batch_size = 32

    indices = rng.choice(
        len(y),
        size=batch_size,
        replace=False
    )

    inputs = X[indices].reshape(
        batch_size,
        -1
    )

    labels = y[indices]

    network = create_mfcc_network()

    loss, gradients = loss_and_gradients(
        network,
        inputs,
        labels
    )

    print("Input batch shape:", inputs.shape)

    print(
        "Class distribution:",
        np.bincount(labels, minlength=3)
    )

    print("Batch loss:", loss)

    print(
        "Network parameters:",
        network.num_parameters
    )

    print_gradient_statistics(
        network,
        gradients
    )

    verify_tensorflow_gradients(
        network,
        inputs,
        labels,
        gradients
    )

    gradient_memory = sum(
        gradient["weights"].nbytes
        + gradient["biases"].nbytes
        for gradient in gradients
    )

    print("\n--- Gradient Memory Requirements ---")

    print(
        "Parameter memory:",
        network.parameter_memory,
        "bytes"
    )

    print(
        "Gradient memory:",
        gradient_memory,
        "bytes"
    )

    print(
        "Parameters + gradients:",
        network.parameter_memory + gradient_memory,
        "bytes"
    )


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Backpropagation Experiment")
    print("==========================")

    network, inputs, labels, gradients = (
        demo_experiment()
    )

    verify_numerical_gradients(
        network,
        inputs,
        labels,
        gradients
    )

    verify_tensorflow_gradients(
        network,
        inputs,
        labels,
        gradients
    )

    mfcc_experiment()

    print("\nAll backpropagation tests passed!")


if __name__ == "__main__":
    main()