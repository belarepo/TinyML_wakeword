import numpy as np
import matplotlib.pyplot as plt

from scripts.project_paths import NORMALIZED_DIR

from scripts.experiments.neural_networks.forward_propagation import (
    create_demo_network,
    create_mfcc_network,
)

from scripts.experiments.neural_networks.backpropagation import (
    loss_and_gradients,
)

from scripts.experiments.neural_networks.loss_functions import (
    sparse_cross_entropy,
    classification_accuracy,
)


# ==========================================
# Stochastic Gradient Descent optimizer
# ==========================================

class SGD:

    def __init__(self, learning_rate=0.01):

        if not np.isfinite(learning_rate):
            raise ValueError("Invalid learning rate")

        if learning_rate <= 0:
            raise ValueError(
                "Learning rate must be positive"
            )

        self.learning_rate = np.float32(
            learning_rate
        )

        self.iterations = 0

    def step(self, network, gradients):

        if len(network.layers) != len(gradients):
            raise ValueError(
                "Gradient count mismatch"
            )

        # Validate all gradients before updating
        for layer, gradient in zip(
            network.layers,
            gradients
        ):

            for name in ("weights", "biases"):

                parameter = getattr(layer, name)
                g = gradient[name]

                if parameter.shape != g.shape:
                    raise ValueError(
                        "Gradient shape mismatch"
                    )

                if not np.all(np.isfinite(g)):
                    raise ValueError(
                        "Non-finite gradient detected"
                    )

        # Parameter updates
        for layer, gradient in zip(
            network.layers,
            gradients
        ):

            layer.weights -= (
                self.learning_rate
                * gradient["weights"]
            )

            layer.biases -= (
                self.learning_rate
                * gradient["biases"]
            )

        self.iterations += 1


# ==========================================
# Mathematical gradient descent experiment
# ==========================================

def quadratic_experiment():

    print("\n--- Quadratic Optimization ---")

    learning_rates = [
        0.01,
        0.1,
        0.5,
        0.9,
        1.1
    ]

    iterations = 20

    histories = {}

    for learning_rate in learning_rates:

        w = -1.0

        parameter_history = [w]
        loss_history = [(w - 2.0) ** 2]

        for _ in range(iterations):

            gradient = 2.0 * (w - 2.0)

            w -= learning_rate * gradient

            parameter_history.append(w)

            loss_history.append(
                (w - 2.0) ** 2
            )

        histories[learning_rate] = {
            "parameters": parameter_history,
            "losses": loss_history,
        }

        print(
            f"LR={learning_rate:<5}"
            f" Final w={w:12.6f}"
            f" Final loss={loss_history[-1]:14.6f}"
        )

    assert histories[0.5]["losses"][1] == 0.0

    assert (
        histories[0.1]["losses"][-1]
        < histories[0.1]["losses"][0]
    )

    assert (
        histories[1.1]["losses"][-1]
        > histories[1.1]["losses"][0]
    )

    print("Quadratic optimization verified!")

    return histories


# ==========================================
# First neural network parameter update
# ==========================================

def single_update_experiment():

    print("\n--- Single Parameter Update ---")

    network = create_demo_network()

    inputs = np.array(
        [[1.2, -0.5, 0.8]],
        dtype=np.float32
    )

    labels = np.array(
        [0],
        dtype=np.int32
    )

    optimizer = SGD(
        learning_rate=0.1
    )

    loss_before, gradients = (
        loss_and_gradients(
            network,
            inputs,
            labels
        )
    )

    weight_before = float(
        network.layers[0].weights[0, 0]
    )

    weight_gradient = float(
        gradients[0]["weights"][0, 0]
    )

    expected_weight = (
        weight_before
        - float(optimizer.learning_rate)
        * weight_gradient
    )

    logits_before = network.forward(
        inputs
    )

    optimizer.step(
        network,
        gradients
    )

    logits_after = network.forward(
        inputs
    )

    loss_after = sparse_cross_entropy(
        logits_after,
        labels
    )

    weight_after = float(
        network.layers[0].weights[0, 0]
    )

    print("Learning rate:", optimizer.learning_rate)

    print("\nWeight before:", weight_before)
    print("Weight gradient:", weight_gradient)
    print("Expected weight:", expected_weight)
    print("Actual weight:", weight_after)

    print("\nLogits before:", logits_before)
    print("Logits after:", logits_after)

    print("\nLoss before:", loss_before)
    print("Loss after:", loss_after)

    print(
        "Loss reduction:",
        float(loss_before - loss_after)
    )

    print(
        "Relative loss reduction:",
        f"{100 * (1 - loss_after / loss_before):.4f}%"
    )

    np.testing.assert_allclose(
        weight_after,
        expected_weight,
        atol=1e-7
    )

    assert loss_after < loss_before

    assert optimizer.iterations == 1

    print("\nSingle update verification passed!")


# ==========================================
# TensorFlow SGD reference verification
# ==========================================

def verify_tensorflow_update():

    import tensorflow as tf

    print("\n--- TensorFlow SGD Verification ---")

    network = create_demo_network()

    inputs = np.array(
        [[1.2, -0.5, 0.8]],
        dtype=np.float32
    )

    labels = np.array(
        [0],
        dtype=np.int32
    )

    learning_rate = 0.1

    variables = []

    for layer in network.layers:

        variables.append(
            tf.Variable(layer.weights)
        )

        variables.append(
            tf.Variable(layer.biases)
        )

    # Independent TensorFlow forward/backward pass
    with tf.GradientTape() as tape:

        activation = tf.convert_to_tensor(
            inputs
        )

        for i in range(len(network.layers)):

            activation = (
                tf.matmul(
                    activation,
                    variables[2 * i]
                )
                + variables[2 * i + 1]
            )

            if i < len(network.layers) - 1:

                activation = tf.nn.relu(
                    activation
                )

        tf_loss = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels,
                logits=activation
            )
        )

    tf_gradients = tape.gradient(
        tf_loss,
        variables
    )

    tf_optimizer = tf.keras.optimizers.SGD(
        learning_rate=learning_rate
    )

    tf_optimizer.apply_gradients(
        zip(tf_gradients, variables)
    )

    # Independent NumPy update
    loss, gradients = loss_and_gradients(
        network,
        inputs,
        labels
    )

    optimizer = SGD(
        learning_rate=learning_rate
    )

    optimizer.step(
        network,
        gradients
    )

    np.testing.assert_allclose(
        loss,
        float(tf_loss),
        atol=1e-6
    )

    maximum_difference = 0.0

    for i, layer in enumerate(network.layers):

        references = {
            "weights": variables[2 * i].numpy(),
            "biases": variables[2 * i + 1].numpy(),
        }

        for name, reference in references.items():

            actual = getattr(
                layer,
                name
            )

            difference = np.max(
                np.abs(actual - reference)
            )

            maximum_difference = max(
                maximum_difference,
                float(difference)
            )

            np.testing.assert_allclose(
                actual,
                reference,
                atol=1e-6,
                rtol=1e-5
            )

            print(
                f"Layer {i + 1} {name:<8}: "
                f"max difference = {difference:.8e}"
            )

    print(
        "Overall maximum difference:",
        maximum_difference
    )

    print("TensorFlow SGD verification passed!")


# ==========================================
# Load a fixed MFCC training batch
# ==========================================

def load_training_batch():

    with np.load(
        NORMALIZED_DIR / "train.npz",
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(y),
        size=32,
        replace=False
    )

    inputs = X[indices].reshape(
        len(indices),
        -1
    )

    labels = y[indices]

    print("\n--- Fixed MFCC Training Batch ---")

    print("Input shape:", inputs.shape)

    print(
        "Class distribution:",
        np.bincount(labels, minlength=3)
    )

    return inputs, labels


# ==========================================
# Learning rate comparison
# ==========================================

def learning_rate_experiment(inputs, labels):

    print("\n--- Learning Rate Comparison ---")

    learning_rates = [
        0.0001,
        0.001,
        0.01,
        0.05,
        0.1
    ]

    iterations = 100

    histories = {}

    for learning_rate in learning_rates:

        # Identical initialization for every experiment
        network = create_mfcc_network()

        optimizer = SGD(
            learning_rate=learning_rate
        )

        initial_logits = network.forward(
            inputs
        )

        initial_loss = sparse_cross_entropy(
            initial_logits,
            labels
        )

        initial_accuracy = classification_accuracy(
            initial_logits,
            labels
        )

        loss_history = [float(initial_loss)]

        accuracy_history = [
            float(initial_accuracy)
        ]

        gradient_history = []

        for step in range(iterations):

            loss, gradients = loss_and_gradients(
                network,
                inputs,
                labels
            )

            gradient_norm = np.sqrt(
                sum(
                    np.sum(g["weights"] ** 2)
                    + np.sum(g["biases"] ** 2)
                    for g in gradients
                )
            )

            gradient_history.append(
                float(gradient_norm)
            )

            optimizer.step(
                network,
                gradients
            )

            logits = network.forward(
                inputs
            )

            current_loss = sparse_cross_entropy(
                logits,
                labels
            )

            accuracy = classification_accuracy(
                logits,
                labels
            )

            if not np.isfinite(current_loss):

                print(
                    f"Non-finite loss at iteration "
                    f"{step + 1}"
                )

                break

            loss_history.append(
                float(current_loss)
            )

            accuracy_history.append(
                float(accuracy)
            )

        histories[learning_rate] = {
            "losses": loss_history,
            "accuracies": accuracy_history,
            "gradient_norms": gradient_history,
        }

        print(
            f"\nLearning rate: {learning_rate}"
        )

        print(
            "Completed updates:",
            len(loss_history) - 1
        )

        print("Initial loss:", loss_history[0])
        print("Final loss:", loss_history[-1])
        print("Minimum loss:", min(loss_history))

        print(
            "Initial accuracy:",
            f"{100 * accuracy_history[0]:.2f}%"
        )

        print(
            "Final accuracy:",
            f"{100 * accuracy_history[-1]:.2f}%"
        )

        print(
            "Initial gradient norm:",
            gradient_history[0]
        )

        print(
            "Final recorded gradient norm:",
            gradient_history[-1]
        )

    # Verify a conservative learning rate
    reference = histories[0.001]

    assert len(reference["losses"]) == iterations + 1

    assert (
        reference["losses"][-1]
        < reference["losses"][0]
    )

    print("\nLearning rate experiment passed!")

    return histories


# ==========================================
# Visualization
# ==========================================

def plot_results(
    quadratic_histories,
    training_histories
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9)
    )

    # Quadratic optimization
    for lr, history in quadratic_histories.items():

        axes[0, 0].plot(
            np.maximum(history["losses"], 1e-12),
            label=f"LR={lr}"
        )

    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Quadratic Optimization")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    # MFCC batch loss
    for lr, history in training_histories.items():

        axes[0, 1].plot(
            history["losses"],
            label=f"LR={lr}"
        )

    axes[0, 1].set_title("MFCC Batch Training Loss")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Cross-Entropy")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    # MFCC batch accuracy
    for lr, history in training_histories.items():

        axes[1, 0].plot(
            np.asarray(history["accuracies"]) * 100,
            label=f"LR={lr}"
        )

    axes[1, 0].set_title("MFCC Batch Accuracy")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    # Gradient magnitude
    for lr, history in training_histories.items():

        axes[1, 1].plot(
            history["gradient_norms"],
            label=f"LR={lr}"
        )

    axes[1, 1].set_title("Global Gradient L2 Norm")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Gradient Norm")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(
        "Gradient Descent and Learning Rate Analysis",
        fontsize=16
    )

    fig.tight_layout()

    plt.show()


# ==========================================
# Main
# ==========================================

def main():

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("Gradient Descent Experiment")
    print("===========================")

    quadratic_histories = (
        quadratic_experiment()
    )

    single_update_experiment()

    verify_tensorflow_update()

    inputs, labels = load_training_batch()

    training_histories = (
        learning_rate_experiment(
            inputs,
            labels
        )
    )

    print("\nAll gradient descent tests passed!")

    plot_results(
        quadratic_histories,
        training_histories
    )


if __name__ == "__main__":
    main()