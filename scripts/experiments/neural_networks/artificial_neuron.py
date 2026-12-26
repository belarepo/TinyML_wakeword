import numpy as np


def weighted_sum(inputs, weights, bias):
    inputs = np.asarray(inputs, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)

    if inputs.ndim != 1 or weights.ndim != 1:
        raise ValueError("Inputs and weights must be 1D arrays")

    if inputs.shape != weights.shape:
        raise ValueError("Inputs and weights must have the same shape")

    return np.dot(inputs, weights) + np.float32(bias)


def relu(value):
    return np.maximum(np.float32(0.0), value)


def neuron(inputs, weights, bias):
    z = weighted_sum(inputs, weights, bias)
    output = relu(z)

    return z, output


def main():
    inputs = np.array(
        [1.2, -0.5, 0.8],
        dtype=np.float32
    )

    weights = np.array(
        [0.6, -0.4, 0.3],
        dtype=np.float32
    )

    bias = np.float32(-0.2)

    products = inputs * weights

    z, output = neuron(inputs, weights, bias)

    print("Artificial Neuron Experiment")
    print("============================")

    print("\n--- Parameters ---")
    print("Inputs:", inputs)
    print("Weights:", weights)
    print("Bias:", bias)

    print("\n--- Computation ---")

    for i, product in enumerate(products):
        print(
            f"x{i + 1} * w{i + 1} = "
            f"{inputs[i]:.4f} * {weights[i]:.4f}"
            f" = {product:.4f}"
        )

    print(f"\nSum of products: {np.sum(products):.4f}")
    print(f"Pre-activation: {z:.4f}")
    print(f"ReLU output: {output:.4f}")

    print("\n--- Resource Requirements ---")

    num_inputs = inputs.size
    num_parameters = weights.size + 1

    print("Number of inputs:", num_inputs)
    print("Number of weights:", weights.size)
    print("Number of biases: 1")
    print("Total parameters:", num_parameters)
    print("MAC operations:", num_inputs)
    print("Float32 parameter memory:",
          num_parameters * 4, "bytes")

    print("\n--- Verification ---")

    assert np.isclose(z, 0.96)
    assert np.isclose(output, 0.96)

    assert np.isclose(relu(-2.0), 0.0)
    assert np.isclose(relu(2.0), 2.0)

    print("All neuron tests passed!")


if __name__ == "__main__":
    main()